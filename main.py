import os
import argparse
import csv
import cv2
import numpy as np
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils as mp_drawing
from mediapipe.tasks.python.vision import drawing_styles as mp_drawing_styles
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections

# ==========================================
# Configuration Parameters
# ==========================================
WINDOW_SIZE_US = 40000  # イベントの蓄積時間（スライディングウィンドウのサイズ）: 40ms
STEP_SIZE_US = 10000    # フレームの進行幅（スライディングウィンドウのステップ）: 10ms
POLARITY_MODE = "BOTH"  # 極性の処理: "ON", "OFF", "BOTH"
BLUR_KERNEL_SIZE = (5, 5) # ランドマーク検出前のGaussianBlurカーネルサイズ
PERCENTILE = 99         # 2D画像化時の正規化に使用するパーセンタイル値

# ==========================================
# CSV Events Iterator
# ==========================================
# CSVファイルからイベントを読み込むイテレータ
# フォーマット:
#   1行目: %geometry:W,H （解像度情報）
#   2行目以降: x, y, polarity, timestamp
EVENT_DTYPE = np.dtype([('x', '<u2'), ('y', '<u2'), ('p', '<i2'), ('t', '<i8')])

class CsvEventsIterator:
    """CSVファイルからイベントデータを読み込み、delta_t単位で返すイテレータ"""

    def __init__(self, input_path, delta_t):
        self._delta_t = delta_t
        self._width, self._height = self._parse_geometry(input_path)
        self._events = self._load_events(input_path)
        self._index = 0

    @staticmethod
    def _parse_geometry(path):
        """CSVファイルの先頭行から %geometry:W,H を解析して (width, height) を返す"""
        with open(path, 'r') as f:
            first_line = f.readline().strip()
        if not first_line.startswith('%geometry:'):
            raise ValueError(
                f"CSVファイルの1行目に '%geometry:W,H' が必要です。"
                f"取得された行: '{first_line}'"
            )
        dims = first_line.split(':')[1]
        w, h = dims.split(',')
        return int(w), int(h)

    @staticmethod
    def _load_events(path):
        """CSVファイルからイベントデータを読み込み、構造化NumPy配列を返す"""
        rows = []
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                # コメント行・空行をスキップ
                if not line or line.startswith('%'):
                    continue
                parts = line.split(',')
                if len(parts) != 4:
                    continue
                try:
                    x = int(parts[0].strip())
                    y = int(parts[1].strip())
                    p = int(parts[2].strip())
                    t = int(parts[3].strip())
                    rows.append((x, y, p, t))
                except ValueError:
                    # ヘッダ行等、数値変換できない行はスキップ
                    continue

        if not rows:
            raise ValueError("CSVファイルに有効なイベントデータがありません。")

        events = np.array(rows, dtype=EVENT_DTYPE)
        # タイムスタンプ順にソート
        events.sort(order='t')
        return events

    def get_size(self):
        """解像度を (height, width) で返す（EventsIteratorと同じインターフェース）"""
        return self._height, self._width

    def __iter__(self):
        self._index = 0
        if len(self._events) == 0:
            return self
        self._current_t = int(self._events['t'][0])
        return self

    def __next__(self):
        if self._index >= len(self._events):
            raise StopIteration

        t_end = self._current_t + self._delta_t
        # 現在の時間ウィンドウ内のイベントを取得
        mask = (self._events['t'][self._index:] < t_end)
        count = int(np.sum(mask))
        chunk = self._events[self._index:self._index + count]
        self._index += count
        self._current_t = t_end
        return chunk


def main():
    parser = argparse.ArgumentParser(description="2D Facial Landmark Detection from Event Camera data (RAW/CSV)")
    parser.add_argument("--input", type=str, required=True, help="Path to input .raw or .csv file")
    parser.add_argument("--out_dir", type=str, default="output", help="Directory to save output video and images")
    args = parser.parse_args()

    # 出力用ディレクトリを作成
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Initialize EventsIterator (ファイル形式を自動判定)
    input_ext = os.path.splitext(args.input)[1].lower()
    if input_ext == '.csv':
        mv_iterator = CsvEventsIterator(input_path=args.input, delta_t=STEP_SIZE_US)
    elif input_ext == '.raw':
        from metavision_core.event_io import EventsIterator
        mv_iterator = EventsIterator(input_path=args.input, delta_t=STEP_SIZE_US)
    else:
        raise ValueError(f"未対応のファイル形式です: '{input_ext}' (.raw または .csv を指定してください)")

    height, width = mv_iterator.get_size()
    print(f"Camera Resolution: {width}x{height}")

    # 2. Setup Sliding Window Buffer
    num_steps_in_window = max(1, WINDOW_SIZE_US // STEP_SIZE_US)
    event_buffer = deque(maxlen=num_steps_in_window)

    # 3. Setup MediaPipe Face Landmarker (Tasks API)
    base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False
    )
    face_landmarker = vision.FaceLandmarker.create_from_options(options)

    # 4. Setup VideoWriter
    fps = 1000000 // STEP_SIZE_US
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_out_path = os.path.join(args.out_dir, "result.mp4")
    out = cv2.VideoWriter(video_out_path, fourcc, fps, (width, height))

    print(f"Processing started. Output FPS will be {fps}.")
    print("Press 'q' to stop.")

    frame_idx = 0
    for events in mv_iterator:
        if events.size == 0:
            continue
            
        # イベントをバッファに追加
        event_buffer.append(events)

        # 十分なイベントがたまっていない初期段階はスキップ（オプション）
        # if len(event_buffer) < num_steps_in_window:
        #     continue

        # バッファ内のイベントを結合
        window_events = np.concatenate(list(event_buffer))

        # 極性のフィルタリング
        if POLARITY_MODE == "ON":
            window_events = window_events[window_events['p'] == 1]
        elif POLARITY_MODE == "OFF":
            window_events = window_events[window_events['p'] == 0]
        # "BOTH" の場合は何もしない（すべてカウント）

        if window_events.size == 0:
            continue

        # 2Dヒストグラムの生成
        img = np.zeros((height, width), dtype=np.float32)
        np.add.at(img, (window_events['y'], window_events['x']), 1)

        # 正規化 (99パーセンタイル値を使用)
        p99 = np.percentile(img, PERCENTILE)
        if p99 > 0:
            img = np.clip(img, 0, p99)
            img = (img / p99 * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

        # ランドマーク検出用の前処理（ぼかし）
        blurred_img = cv2.GaussianBlur(img, BLUR_KERNEL_SIZE, 0)
        
        # MediaPipe用に入力をRGBへ変換
        rgb_img = cv2.cvtColor(blurred_img, cv2.COLOR_GRAY2RGB)

        # ランドマーク検出
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
        detection_result = face_landmarker.detect(mp_image)

        # 表示・保存用のシャープな画像 (BGR変換)
        display_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # 検出結果の描画
        if detection_result.face_landmarks:
            for face_landmarks in detection_result.face_landmarks:
                # 目、鼻、口の輪郭などを描画
                mp_drawing.draw_landmarks(
                    image=display_img,
                    landmark_list=face_landmarks,
                    connections=FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
                )
            # 検出に成功したフレームを画像として保存
            img_path = os.path.join(args.out_dir, f"frame_{frame_idx:06d}.png")
            cv2.imwrite(img_path, display_img)

        # 画面表示
        cv2.imshow("Event Facial Landmarks", display_img)
        
        # 動画保存
        out.write(display_img)
        frame_idx += 1

        # 'q'キーで終了
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Interrupted by user.")
            break

    # クリーンアップ
    out.release()
    cv2.destroyAllWindows()
    face_landmarker.close()
    print("Processing finished.")

if __name__ == "__main__":
    main()
