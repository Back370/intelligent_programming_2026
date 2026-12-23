# LLM 審査役のサーバー (JDG-01)

LLM 審査役 (`docs/architecture.md` §5) のモデルを動かすサーバーの置き方。Modal の GPU と、手元の Windows の PC の GPU のどちらでも、**同じサーバーを同じ API で**動かす。呼ぶ側 (`src/judge/judge.py`) は `--base-url` を変えるだけで切り替えられる。

> **この文書の状態 (2026-12-21)**: Modal (L40S) では動かして確かめた (§10)。Windows の PC ではまだ動かしていないので、§3・§7 の Windows の数字は Modal での実測からの計算。

## 1. 全体像

```
[Mac: judge.py, data/] ──HTTPS + API キー──▶ Modal (L40S)            ┐
                       └─HTTPS + API キー──▶ Windows の PC (Tailscale) ┘ vLLM + Qwen3-Omni (同じ launch.py)
```

| ファイル | 役割 |
|---|---|
| `src/judge/serve/launch.py` | vLLM を起動する。モデル・重みの版・vLLM の版・メモリの設定はここだけに書く。コンテナに 1 ファイルだけ入れるので標準ライブラリだけを使う |
| `src/judge/serve/modal_app.py` | Modal 用。GPU の種類、Volume、Secret だけを決める |
| `src/judge/serve/Dockerfile`・`compose.yaml` | 手元の NVIDIA GPU 用 (Windows は Docker Desktop + WSL 2) |

| 項目 | 値 |
|---|---|
| モデル | `cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit` (Qwen3-Omni-30B-A3B-Instruct の AWQ 4 ビット版)。重みの版は commit `b8f7bfd` に固定 |
| vLLM | 0.35.0 (Qwen3-Omni の文字で答える部分 (thinker) だけを読み込む。音声で答える部分は使わない) |
| API | OpenAI 互換 (`/v1/chat/completions`)。ポート 8000 |
| モデル ID | 応答の `model` は `cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit`。量子化前の ID に付け替えない (`judge_version` は量子化を含めてモデルが変われば変わる決まりのため、§5.1) |

## 2. 何をどこに置くか

| もの | Modal | Windows の PC | Git |
|---|---|---|---|
| 起動のコード (`launch.py`) | イメージに入れる (`/root/launch.py`) | イメージに入れる (`/app/launch.py`) | 入れる |
| 重み (約 28GB) | Volume `auto-vj-judge-hf-cache` (`/root/.cache/huggingface`) | Docker の Volume `auto-vj-judge_hf-cache` (同じ場所) | 入れない |
| vLLM のコンパイル結果 | Volume `auto-vj-judge-vllm-cache` (`/root/.cache/vllm`) | Docker の Volume `auto-vj-judge_vllm-cache` (同じ場所) | 入れない |
| API キー | Secret `auto-vj-judge` の `JUDGE_API_KEY` | リポジトリのルートの `.env` の `JUDGE_API_KEY` | 入れない (`.env` は `.gitignore` 済み) |
| 曲の音声・コマの JPEG | 置かない (問い合わせのたびに送る) | 置かない | 入れない (`data/`) |
| 審査の結果 (`judge.jsonl`・`score.json`) | 置かない | 置かない | 入れない (`data/`、呼ぶ側に残る) |

- 重みはサーバーの中だけに置く。呼ぶ側 (Mac) にはモデルを置かない。
- 重みの置き場所は、Modal も Docker も vLLM の Docker イメージの既定 (`/root/.cache`) にそろえる。
- Windows では、重みを Windows のフォルダ (`C:\...`) ではなく Docker の Volume (WSL 2 の中) に置く。Windows のフォルダを渡すと読み込みが遅い。
- サーバーは起動中に Hugging Face に繋がない (`HF_HUB_OFFLINE=1`)。重みは先に `download` で取ってくる。重みは公開されているので Hugging Face のトークンは要らない。

## 3. 必要なもの

| | Modal | Windows の PC |
|---|---|---|
| GPU | L40S (48GB) | NVIDIA の GPU。**VRAM 32GB を推奨** (RTX 5090 など)。24GB (RTX 4090 など) はぎりぎりで、91 秒の曲までなら設定を絞れば載る計算 (§4、未確認) |
| ドライバ | (Modal が用意) | CUDA 13.2 に対応するもの。PowerShell の `nvidia-smi` で `CUDA Version` が 13.2 以上 |
| ソフト | `modal` (`uv tool install modal` → `modal setup`) | WSL 2、Docker Desktop (WSL 2 バックエンド)。確認: `docker run --rm --gpus all nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi` |
| ディスク | (Volume) | Docker 用に 50GB 以上 (イメージ約 10GB + 重み約 28GB + コンパイル結果) |
| メモリ (RAM) | (Modal が用意) | 32GB 以上が目安。重みの読み込みで WSL 2 が使える量 (既定はホストの半分) を超えたら `%UserProfile%\.wslconfig` の `[wsl2]` に `memory=24GB` などを書く |

## 4. GPU のメモリの使い方

vLLM は起動時に次の順で VRAM を使う。

1. 重みを置く: **19.2GiB** (実測。4 ビットの本体と、量子化していない画像・音声の読み取り部分と語彙の表)。CUDA などのぶんを足すと 19.5GiB
2. 見積もり用のダミーの入力で、計算に一時的に使う量を測る: 0.3GiB (実測)
3. CUDA graph を作る: 0.1GiB (実測。`JUDGE_ENFORCE_EAGER=1` なら作らない)
4. VRAM 全体 × `JUDGE_GPU_MEMORY_UTILIZATION` までの残りを、会話の履歴 (KV キャッシュ) に使う。1 トークン約 97KB (実測。L40S では 20.2GiB で 217,088 トークン) なので、32,768 トークンで約 3.1GiB

合わせると、重みなどで約 20GiB + 履歴。GPU ごとの見込み (計算。Windows では画面の表示などで 1GiB ほど少なくなることがある):

| VRAM | `JUDGE_GPU_MEMORY_UTILIZATION` | 履歴に使える量 | 設定 |
|---|---|---|---|
| 48GB (L40S) | 0.90 | 約 20GiB (21 万トークン) | 既定のまま (実測) |
| 32GB (RTX 5090) | 0.90 | 約 9GiB (9 万トークン) | 既定のまま |
| 24GB (RTX 4090) | 0.95 | 約 2GiB (2 万トークン) | `JUDGE_MAX_MODEL_LEN=18432`、`JUDGE_MAX_NUM_SEQS=1`。91 秒の曲 (約 1.7 万トークン) まで。画面を別の GPU で出すこと |
| 16GB 以下 | | 載らない | |

1 回の問い合わせの長さ: 1 コマ (320×240) 約 80 トークン、音声 1 秒約 12.5 トークン。2 案を 1 秒 1 コマで渡すと、91 秒の曲で **16,716 トークン** (実測)、120 秒の曲で約 2.2 万トークン (計算)。

| 環境変数 | 既定 | 意味 | 下げると |
|---|---|---|---|
| `JUDGE_MAX_MODEL_LEN` | 32768 | 1 回の問い合わせの最大トークン数 | 履歴に要る VRAM が減る。長い曲が送れなくなる |
| `JUDGE_GPU_MEMORY_UTILIZATION` | 0.90 | vLLM が確保する VRAM の割合 | 画面の表示や他のソフトに VRAM を残せる |
| `JUDGE_MAX_NUM_SEQS` | 4 | 同時に処理する問い合わせの数 (審査は 1 件ずつ聞く) | 計算に一時的に使う量が減る |
| `JUDGE_MAX_IMAGES` | 384 | 1 回に渡せる画像の数 (2 案 × 192 秒) | 起動時の見積もりが小さくなる。長い曲が送れなくなる |
| `JUDGE_ENFORCE_EAGER` | 0 | 1 で CUDA graph を作らない | 起動が速く VRAM が少し減る。生成は遅くなる |

Modal は `launch.py` の既定値で動かす。Windows は `.env` に書けば変えられる (`compose.yaml` が渡す)。

**困ったとき**

| 起動のログ・エラー | 対処 |
|---|---|
| `Free memory on device ... is less than desired GPU memory utilization` | 他に GPU を使っているソフト (ゲーム、ブラウザ、学習中の方策など) を閉じる。画面を同じ GPU で出しているなら `JUDGE_GPU_MEMORY_UTILIZATION=0.85` に下げる |
| `No available memory for the cache blocks`、`max_model_len ... is larger than the maximum number of tokens that can be stored in KV cache` | 重みを置いた残りが足りない。`JUDGE_MAX_MODEL_LEN` を下げる (例 24576)、`JUDGE_ENFORCE_EAGER=1`。それでも駄目なら VRAM が足りない |
| 問い合わせで `At most 384 image(s) may be provided` | 曲が長い。`JUDGE_MAX_IMAGES` と `JUDGE_MAX_MODEL_LEN` を上げる |
| 問い合わせで `maximum context length` を超えた | `JUDGE_MAX_MODEL_LEN` を上げる |
| 問い合わせの途中で `CUDA out of memory` | `JUDGE_MAX_NUM_SEQS=1` にする |

- 起動のログの `Maximum concurrency for 32768 tokens per request` が 1 以上なら、最長の問い合わせが 1 件は入る。
- vLLM は確保した VRAM を返さない。同じ GPU で方策の学習 (`src/policy/train_ppo.py`) などを動かすときは、サーバーを止めるか `JUDGE_GPU_MEMORY_UTILIZATION` を下げる。

## 5. API キー

サーバーは外から届くので、キーなし・16 文字未満のキーでは起動しない (`launch.py`)。呼ぶ側も同じキーを `.env` の `JUDGE_API_KEY` から読む (`src/judge/client.py`)。

```bash
python -c "import secrets; print(secrets.token_hex(24))"   # キーを作る。.env に JUDGE_API_KEY=<キー> と書く
```

Modal と Windows で同じキーを使ってよい。漏れたら作り直し、Modal の Secret と `.env` の両方を差し替える。

## 6. Modal で動かす

リポジトリのルートで。

```bash
uv tool install modal && modal setup                          # 最初の 1 回 (ログイン)
modal secret create auto-vj-judge JUDGE_API_KEY=<キー>         # 最初の 1 回
modal run src/judge/serve/modal_app.py                        # 重みを Volume に取ってくる (GPU は使わない)
modal deploy src/judge/serve/modal_app.py                     # サーバーを置く。URL (https://<ユーザー名>--auto-vj-judge-judgeserver.us-east.modal.direct) が出る
curl -H "Authorization: Bearer $JUDGE_API_KEY" https://<URL>/v1/models   # 確認
```

- 問い合わせがあると GPU が起動し、5 分間問い合わせがなければ止まる。止まっているあいだは GPU の料金はかからない。
- 止まった状態からの起動は約 2 分 (実測。重みの読み込み約 30 秒など)。いちばん最初だけ、vLLM のコンパイルが入って約 3 分。2 回目からはコンパイル結果を Volume から読む。
- 起動中の問い合わせには、Modal が待たずに `503 {"error":"no upstreams available"}` を返す。本文が大きい (審査は base64 で約 23MB) と、受け取りきる前に接続を切られて `Broken pipe` になる。`client.py` はこれらのエラーが出たら、軽い `GET /models` を 10 秒おきに送って起動しきるのを待ち (最大 20 分)、それから送り直す。呼ぶ側は何もしなくてよい。
- 同時に動かすのは 1 台まで (`max_containers=1`)。
- 使わなくなったら `modal app stop auto-vj-judge`。Volume を消すときは `modal volume delete auto-vj-judge-hf-cache` (次に使うときは重みを取り直す)。

## 7. Windows の PC で動かす

リポジトリのルート (PowerShell) で。`.env` に `JUDGE_API_KEY` を書いておく。

```powershell
docker compose --env-file .env -f src/judge/serve/compose.yaml run --rm judge download   # 最初の 1 回 (約 28GB)
docker compose --env-file .env -f src/judge/serve/compose.yaml up -d                     # 起動
docker compose --env-file .env -f src/judge/serve/compose.yaml logs -f judge             # 起動の様子 (数分)
curl.exe -H "Authorization: Bearer <キー>" http://127.0.0.1:8000/v1/models              # 確認
docker compose --env-file .env -f src/judge/serve/compose.yaml down                      # 止める
```

サーバーはこの PC の `127.0.0.1:8000` でだけ待ち受ける。Windows のファイアウォールで 8000 を開けない。

- **この PC で judge.py も動かす**: `--base-url http://127.0.0.1:8000/v1`。`data/` (コマの JPEG と score.json) をこの PC に置く。
- **Mac から呼ぶ**: Windows の PC と Mac を同じ Tailscale のネットワークに入れ、Windows で `tailscale serve --bg --https=443 http://127.0.0.1:8000` を実行する。`--base-url https://<PC 名>.<tailnet 名>.ts.net/v1` で呼べる。**`tailscale funnel` は使わない** (誰でも届くようになる)。

## 8. 呼ぶ側と、切り替え

```bash
# Modal
python -m src.judge.judge data/<song_id>/ --audio <曲の音声> \
    --base-url https://<Modal の URL>/v1 --model cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit
# Windows の PC (Mac から Tailscale 越し)
python -m src.judge.judge data/<song_id>/ --audio <曲の音声> \
    --base-url https://<PC 名>.<tailnet 名>.ts.net/v1 --model cyankiwi/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit
```

どちらも同じモデル・同じ重みの版・同じ vLLM の版なので、`judge_version` は変わらない。ただし GPU の種類が違うと、temperature 0 でも答えがわずかに変わることがある。JDG-02 の測定と、報酬モデル (RWD-02) の学習データを集めるあいだは、どちらか一方に決めて使う。

## 9. 費用の目安 (Modal)

| | 目安 |
|---|---|
| L40S | 1 秒 $0.000553 (1 時間約 $2.0)。2026-12 の料金表。使う前に https://modal.com/pricing で確かめる |
| 1 回の審査 | 91 秒の曲で 1 件 4〜7 秒 (実測)。750 ペア × 順番を入れ替えて 2 回 = 1,500 回で約 2.5 時間、約 $5 |
| 起動 | 止まった状態からの起動ごとに約 2 分ぶん (約 $0.07)。最後の問い合わせのあと 5 分ぶん (約 $0.17) |
| 重みの取得 | CPU だけ。1 回 (約 2 分) |
| 聞き方 v2・v3 (`probe.py`) | 1 件 2.4〜3.9 秒、約 5,300〜5,900 トークン (実測)。311 秒の曲の 2 組 (30 秒ずつ 10 範囲 × 順番を入れ替えて 2 回 = 40 件) で、v2 は約 2 分 (約 $0.07)。v3 (動画) は起動後の最初の 1 件だけ約 90 秒かかるので約 3.6 分 (約 $0.12) |

**実際にかかった額 (2026-12-23、v3 を 1 曲試した日)**: `modal billing report --for today --resolution h --tz local --show-resources` で、L40S $1.37 を含めて合計 **$1.40**。うち問い合わせの処理 (v3 を 2 回 (1 回目は動画の作り方の誤りでやり直し)、v2 を 1 回、計 120 件) は約 12 分 (約 $0.4) で、残りは起動とつまずき (トークン数の上限超えで 3 回起動し直した) と、問い合わせのあと止めるまでの待ち時間。`modal container stop` で止めたあと、数分のあいだに新しいコンテナが 3 回起動しかけた (起動の途中で止めた)。

同じ日の 2 回目 (偏りの切り分け、`judge_check.md` 結果 4) は 390 件で、問い合わせの処理が約 18 分、17 時台の請求が $0.81。この日の合計は $2.21。

**止め方**: 最後の問い合わせから `scaledown_window` (5 分) が過ぎるまでは、`modal container stop` で止めても新しいコンテナがすぐ作られる (2 回目は 30 秒おきに 10 回以上)。止めても費用はほとんど減らないので、終わったら 5 分待ち、`modal container list` で 0 台になったのを確かめる。

## 10. 確認状況

**Modal (L40S) で確かめたこと (2026-12-21)**

- 重みの取得 (`modal run`、約 2 分)、サーバーの配置 (`modal deploy`)、起動 (最初は約 3 分、2 回目から約 2 分)。
- VRAM: 重み 19.2GiB、一時的な計算 0.3GiB、CUDA graph 0.1GiB、履歴 20.2GiB (217,088 トークン)。
- 本番と同じ大きさの問い合わせ: 91 秒の合成音声 (wav、44.1kHz ステレオ) と 2 案 × 91 コマ (320×240 JPEG) を `judge.py` と同じ形 (`build_content`) で送り、構造化出力の判定が日本語の理由付きで返った。入力 16,716 トークン、出力 83 トークン、1 件 4〜7 秒。送った量は base64 で約 23MB。
- 止まった状態からの最初の問い合わせが、`client.py` の待ち直しで通ること。
- 映像を動画 (mp4、`video_url` の data URL) で渡す問い合わせ (聞き方 v3、2026-12-23)。320×240・1 秒 3 コマ・約 30 秒の動画 2 本と音声で約 5,300 トークン。動画は `--limit-mm-per-prompt` の video で 2 本まで、`--mm-processor-kwargs` で 1 コマ 320×240 の画素数までにしている。
- 起動のログに、最後の層の一部の重みが float16 で保存されていて bfloat16 に変換した、という警告が 7 件出る。読み込み時に変換されるだけなので、そのままにしている。

**Modal 以外で確かめたこと**: 起動コマンドの組み立てと API キーの検査 (`tests/judge/test_serve.py`)、Dockerfile と `launch.py` の vLLM の版の一致、ポートを 127.0.0.1 にだけ公開していること、`docker compose config`。

**未確認**: Windows の PC での起動 (Docker のイメージのビルド、RTX 50 系 (sm_120) で AWQ 4 ビット版の MoE が動くか、VRAM の量)、本物の曲と本物の映像での判定の質 (JDG-02 で測る。実曲で試した結果は [`judge_check.md`](judge_check.md)。今の聞き方では見分けられていない)、wav 以外の音声 (mp3 など。実曲は 16kHz モノラルの wav にして渡した)。
