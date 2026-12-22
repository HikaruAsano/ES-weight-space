# P2〜P4　実モデルのブロック探索

`qwen_es.py` は言語モデルをローカルで読み込み、重みを直接摂動して、生成した回答を採点する。既定のモデルは Qwen2.5-1.5B-Instruct。1回の起動で1モデル・1課題・1制御条件・1シードを扱う。次の例は実行手順であり、モデルの改善を示す結果は含まない。

## ga30 での動作確認

計算資源のプロジェクトは `ga30`。ログインノードで [セットアップスクリプト](../scripts/setup_qwen.sh) を用いて環境とキャッシュを用意する。以下の Python コマンドは GPU を割り当てた計算ノードでリポジトリのルートから実行する。

```bash
work=/work/ga30/$USER/ES-weight-space
cache=$work/cache
export PYTHONPATH="$cache/google-research${PYTHONPATH:+:$PYTHONPATH}"
export NLTK_DATA="$cache/nltk_data"
python_bin=$cache/venv/bin/python
"$python_bin" -B qwen_es.py --smoke --controller uniform \
  --model "$cache/model" --local-files-only --task gsm8k \
  --train-file "$cache/gsm8k/train.jsonl" --heldout-file "$cache/gsm8k/test.jsonl" \
  --output "$work/results/qwen-smoke"
```

`--smoke` は1世代、正負2対、探索用の2問、独立評価の2問、最大64生成トークンを既定値にする。探索は初期中心1回、候補4回、更新後1回、独立評価は前後2回で、計8回・16回答になる。外部制御器はこの規模では呼ばれない。短い生成では解答が途中で切れるため、同点率・採点失敗の内訳・速度・メモリ・実測摂動幅の確認に使う。1世代目で同点が続く場合は開発専用シードで `--max-new-tokens`、`--batch-size`、`--sigma` を順に点検し、比較前に固定する。

### 環境とデータ

- GPU 用 PyTorch と [requirements-qwen.txt](../requirements-qwen.txt) を用意する。Python 標準ライブラリで `python3 -B -m unittest -v test_qwen_es` を実行できる。PyTorch がある場合は重みの復元・再現・感度の CPU テストも行う。
- `--model` はローカルディレクトリまたは Hugging Face の識別子。後者は `--revision` で固定できる。`--local-files-only` はモデルとデータセットのオンライン取得を止める。ローカル JSONL は `--train-file` と `--heldout-file` の両方を渡す。指定を省くと以下の Hugging Face データを使う。
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k) は `main` の train と test。各行には `question` と `answer` が必要。末尾の `#### 数値` を厳密に照合し、符号、小数、3桁区切りのカンマを許す。形式不備と数値の誤りを別々に数える。問題文の末尾に英語で解答形式の指示を加えるため、他のプロンプトや緩い採点による正答率との比較には注意が必要。
- [IFEval](https://huggingface.co/datasets/google/IFEval) は単一の train 分割を `random.Random("ifeval:partition:v1")` で並べ替え、先頭の20%（切り上げ）を評価用に確保する。ローカル版も同じ分割を使う。各行には `key`、`prompt`、`instruction_id_list`、`kwargs` が必要。[Google Research の公式採点器](https://github.com/google-research/google-research/tree/master/instruction_following_eval) の親ディレクトリを `PYTHONPATH` に置き、NLTK の `punkt_tab` を事前に用意する。全制約を満たしたプロンプト単位の strict 正答率を使う。独自分割の一部を探索に使うため、公開ベンチマーク全体のスコアとしては扱えない。
- 各試行の探索集合はシードで選び全世代・全候補に固定する。独立評価の集合はシードを変えても固定する。問題文の重複を除く。`--retention-task` で別課題の保持性能も測れる。こちらも前後の中心だけを採点し、探索や制御器には使わない。

## 比較条件

```bash
"$python_bin" -B qwen_es.py --model "$cache/model" --local-files-only \
  --task gsm8k --train-file "$cache/gsm8k/train.jsonl" --heldout-file "$cache/gsm8k/test.jsonl" \
  --retention-task ifeval --retention-file "$cache/ifeval/test.jsonl" \
  --controller weight_stats --seed 0 --target 0.80 --steps 24 --pairs 16 \
  --batch-size 8 --microbatch-size 8 --heldout-size 32 --max-new-tokens 256 \
  --sigma 0.0002 --update-rms 0.00002 --output "$work/results/gsm8k-weight-stats-0"
```

`--batch-size` は1回の探索評価に使う問題数、`--microbatch-size` は一度に生成する問題数。全候補を同じ greedy decoding で採点する。課題を入れ替える場合は、探索用・独立評価用・保持確認用の3つのファイルもそれぞれの課題に合わせる。既定の目標0.80、摂動幅、更新幅、問題数は動作確認の初期案。未使用シードで検証する前に、目標が初期値より高く、到達を区別できる設定を開発用データで決める。最終比較用の問題を設定調整に使わない。

| 制御条件 | 内容 |
| --- | --- |
| `--controller uniform` | 全要素の分散を同一に保つ |
| `--controller score_only` | P0 の規則で注力先を一巡した後、得点の伸びを使う。既定の6判断では一巡までしか進まない |
| `--controller weight_stats` | 直前世代の感度最大のブロックに注力する |
| `--controller shuffled` | 世代ごとに感度の対応を並べ替え、同じ最大値規則を使う |
| `--controller offline` または `opus` | `--observation score_only`、`weight_stats`、`shuffled`、`errors` のいずれかを渡す。最後は正しい感度と直前の中心の失敗件数を組み合わせる |

第1世代は全条件で等方探索にする。既定の `--cadence 4` では第1、5、9、13、17、21世代の直後に判断し、それぞれ次の最大4世代で同じ操作を使う。全条件で予算を使い切り、更新後の中心で初めて目標に到達した時点を事後集計する。24世代・16対では探索が793評価、独立評価が前後2評価、保持性能を測る場合はさらに2評価となる。候補の一時的な得点は到達判定から除く。未達は上限で打ち切り、`reached` を併記する。

### 摂動、感度と更新

Attention と MLP の2次元重み行列だけを深さ3区分に分ける。番号は浅い側から Attention、MLP の順で0〜5。注力群の1要素あたり分散を他の5倍とし、群の要素数で重み付けした総分散を一定にする。モデル全体を複製した候補集団は保持せず、FP32 の中心と推論用重みを保持し、行列単位で正規乱数を再生成する。正負は同じ乱数を反転し、各候補を常に中心から書き直す。

各ペアの対称差分を h、摂動方向を u、群の標準偏差を s とする。異なるペアから得た h u / s² 同士の内積を平均すると、平滑化した報酬の群別勾配の二乗ノルムを推定できる。同じペア同士を除いているため、有限標本では負の値も生じる。更新は h u の和の方向に進め、全対象要素の二乗平均平方根が `--update-rms` からその15%まで線形に下がるよう調整する。差分が全てゼロなら更新しない。推論時の丸めによって実際の正負差は完全対称にならない場合がある。実測摂動幅は推論精度に丸めた中心からの差で記録する。

## GPU と外部制御器を分離する手順

`--controller offline --observation weight_stats` を選ぶと、判断のたびに `<出力先>/requests/<ID>.json` を書き、応答がなければ終了コード75で停止する。制御器に渡すのはこのファイルだけ。問題文、正解、生成テキスト、重み、シード、独立評価結果は含まれない。失敗件数の条件では、形式不備・誤答・指示違反のうち発生した分類の件数を追加する。

Claude Code が利用できるホストで、申請済みの実験予算の範囲でのみ次の操作を行う。`--credits-disabled` は利用者が従量課金の無効化を確認済みであることを表す。認証情報を計算ノードへ移動しない。

```bash
python3 -B opus_controller.py --directory "$journal" --decision-id "$id" \
  --observation "$output/requests/$id.json" --action "$output/responses/$id.json" \
  --model claude-opus-5-6 --credits-disabled --limit 108
```

`id` は要求ファイル名の拡張子を除いた値。全試行で同じ専用の記録ディレクトリ `journal` を使う。応答を該当する `responses` ディレクトリへ置き、計算側で元のコマンドに `--resume` を加える。応答は `{"focus":null}` または `{"focus":0}`〜`{"focus":5}` の1件を検証して適用する。未確定の送信や利用制限に遭遇した試行は補完せず保留にする。認証済みホストで直接処理する場合に限り `--controller opus --opus-directory "$journal" --credits-disabled` も使える。

## 保存と解釈

- `checkpoint.json` には評価ごとの費用累計、完了した候補の得点、世代ごとの操作・中心得点・感度・対称差分・更新倍率を保存する。再開時は元のモデルから乱数と更新を再現する。完了済みの採点は繰り返さない。実行中に中断した未確定の採点だけは再実行され得る。モデルファイル、実行環境、コードを同じ状態に保つ。更新後のモデル本体は保存しない。
- `summary.json` は完走した試行ごとに生成する。`metrics` に到達回数、独立評価と保持性能の前後差、同点率、実測摂動幅、生成速度を記録する。`cost` は全評価の問題数、入力・生成トークン、生成区間の壁時計秒数と CUDA イベント秒数、PyTorch のピーク割当バイト数、起動から保存までの累積処理時間を含む。キュー待ちや停止中の時間、未完了の採点は含まれない。GPU の課金時間はジョブ記録、外部制御器の使用量は `decision_ids` で紐付けた記録から別途集計する。
- P4 は `--model` とデータを切り替え、固定した制御規則・プロンプト・予算で別系列へ適用する。対応するモデルはチャットテンプレートを持ち、`layers.N.self_attn.*.weight` と `layers.N.mlp.*.weight` を備える decoder-only モデルに限る。全6群が揃わない場合は停止する。この実装の比較対象はブロック選択であり、過去差分への軸配分の検証は合成課題で扱う。
