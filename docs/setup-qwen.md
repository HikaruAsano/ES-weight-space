# ga30 で Qwen の実験環境を準備する

リポジトリのルートから、インターネット接続のある aarch64 ログインノードで実行する。`uv` と `bash` を使い、公開モデルとデータを `/work/ga30/$USER/ES-weight-space/cache` に保存する。セットアップは GPU を使わず、ジョブも投入しない。

```bash
bash scripts/setup_qwen.sh
bash scripts/setup_qwen.sh --check
```

GSM8K だけで最初の試行を行う場合、両コマンドに `--skip-ifeval` を付ける。後からオプションを外して再実行すれば、同じ環境に IFEval を追加できる。取得が中断したときも同じコマンドで再開する。セットアップは既存の仮想環境とダウンロード済みの Hugging Face ファイルを再利用する。

## 保存先と検証範囲

| キャッシュ内の場所 | 内容 |
| --- | --- |
| `venv/`, `python/`, `uv/` | uv 管理の Python 3.10、[CUDA 12.4 用 PyTorch](https://download.pytorch.org/whl/cu124/torch/) 2.5.1、Transformers 4.49.0 と依存パッケージ |
| `model/` | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) の重み、設定、トークナイザ |
| `gsm8k/{train,test}.jsonl` | [GSM8K の main](https://huggingface.co/datasets/openai/gsm8k/tree/e53f048856ff4f594e959d75785d2c2d37b678ee/main) を JSONL に変換。探索用 7,473 問、独立評価用 1,319 問 |
| `ifeval/{train,test}.jsonl` | [IFEval](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) の 541 問を `qwen_es.py` と同じ乱数列で分割。探索用 432 問、独立評価用 109 問 |
| `google-research/`, `nltk_data/` | [Google Research の IFEval 採点器](https://github.com/google-research/google-research/tree/0709b1488f8a92bc7afc8324bda04729b0306f0e/instruction_following_eval) と NLTK の `punkt_tab` |
| `requirements-installed.txt`, `gsm8k-manifest.json`, `manifest.json` | 導入したパッケージのバージョン、取得元のリビジョン、各 JSONL の SHA-256。最後のファイルは IFEval を含むときに保存 |

`--check` はオフラインで PyTorch の CUDA ビルド、モデル設定、チャットテンプレート、重みのヘッダー、データの件数とハッシュを確認する。IFEval を含む場合は採点器の読み込みと文分割も確認する。GPU 上での生成や精度測定は [実モデルの動作確認](qwen.md) で行う。

## 計算ノードでの利用

PBS ジョブ内ではセットアップのうち `--check` のみ実行できる。モデルとデータのパスを明示し、`--local-files-only` を付ける。IFEval を保持性能の評価に使う場合の例を示す。

```bash
work=/work/ga30/$USER/ES-weight-space
cache=$work/cache
export HF_HOME="$cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$cache/google-research" NLTK_DATA="$cache/nltk_data"
"$cache/venv/bin/python" -B qwen_es.py --smoke --controller uniform \
  --model "$cache/model" --local-files-only --task gsm8k \
  --train-file "$cache/gsm8k/train.jsonl" --heldout-file "$cache/gsm8k/test.jsonl" \
  --retention-task ifeval --retention-file "$cache/ifeval/test.jsonl" \
  --output "$work/results/qwen-smoke-retention"
```

保存先を変更する場合は準備時と確認時に `QWEN_CACHE` を同じ絶対パスに設定し、実行例の `cache` にも同じパスを指定する。`QWEN_UV_CACHE` は uv のパッケージキャッシュだけを変更する。
