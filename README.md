# EventLandMarkDetection

イベントカメラのデータ（`.raw` または `.csv`）から2D画像を再構成し、MediaPipe を用いて顔のランドマーク（特徴点）を検出するスクリプトです。

イベントの蓄積時間（スライディングウィンドウ）を設定し、イベントヒストグラムを生成して画像化したうえで顔のメッシュを推定します。

## ディレクトリ構成

```text
EventLandMarkDetection/
├── main.py                  # メイン実行スクリプト
├── test_mp.py               # MediaPipeテスト用スクリプト
├── face_landmarker.task     # MediaPipeの顔ランドマーク推論用モデルファイル
├── input/                   # 入力データの配置場所
├── output/                  # 出力動画および画像の保存先
├── todo.md                  # タスクリスト
└── README.md                # 本ファイル
```

## 依存ライブラリ

仮想環境を作成し、必要なパッケージをインストールしてください。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy opencv-python mediapipe
```

> **注意**: `.raw` ファイルを直接読み込む場合は、Prophesee の `metavision_core`（OpenEB）がシステムにインストールされている必要があります。`.csv` の場合は追加の専用ライブラリ不要で動作します。

## 使い方

1. スクリプトの実行
   `--input` 引数に処理したいイベントデータ（`.raw` または `.csv`）を指定して実行します。

   ```bash
   python main.py --input input/events.csv
   ```

2. オプション指定
   出力先ディレクトリを変更したい場合は `--out_dir` を指定します（デフォルトは `output`）。

   ```bash
   python main.py --input input/events.csv --out_dir output_custom
   ```

## 出力物

指定した出力ディレクトリ（デフォルト: `output/`）に以下のファイルが生成されます。

- `result.mp4`: ランドマーク検出結果を描画した出力動画
- `frame_XXXXXX.png`: 顔が正常に検出されたフレームごとの画像ファイル

## スクリプト内パラメータ

`main.py` の上部にある以下のパラメータを変更することで、動作を調整できます。

- `WINDOW_SIZE_US`: イベントの蓄積時間（デフォルト: 40000 μs = 40ms）
- `STEP_SIZE_US`: スライディングウィンドウの進行幅（デフォルト: 10000 μs = 10ms）
- `POLARITY_MODE`: 使用するイベントの極性（`"ON"`, `"OFF"`, `"BOTH"`）
- `BLUR_KERNEL_SIZE`: ランドマーク検出前のガウシアンブラーのカーネルサイズ
- `PERCENTILE`: 2D画像化時の正規化に使用するパーセンタイル値
