# LLM 審査役のサーバー (JDG-01)

LLM 審査役 (`docs/architecture.md` §5) のモデルを動かすサーバーの置き方。Modal の GPU と、手元の Windows の PC の GPU のどちらでも、**同じサーバーを同じ API で**動かす。呼ぶ側 (`src/judge/judge.py`) は `--base-url` を変えるだけで切り替えられる。

> **この文書の状態 (2026-12-21)**: GPU のある環境ではまだ動かしていない。確かめたのは起動コマンドの組み立て (テスト)、Modal のアプリ定義の読み込み、`docker compose config` だけ。メモリと費用の数字は見積もり。動かしたら §8 を更新する。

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
| GPU | L40S (48GB) | NVIDIA の GPU。**VRAM 32GB を推奨** (RTX 5090 など)。24GB では載らないおそれが高い (§4、未確認) |
| ドライバ | (Modal が用意) | CUDA 13.2 に対応するもの。PowerShell の `nvidia-smi` で `CUDA Version` が 13.2 以上 |
| ソフト | `modal` (`uv tool install modal` → `modal setup`) | WSL 2、Docker Desktop (WSL 2 バックエンド)。確認: `docker run --rm --gpus all nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi` |
| ディスク | (Volume) | Docker 用に 50GB 以上 (イメージ約 10GB + 重み約 28GB + コンパイル結果) |
| メモリ (RAM) | (Modal が用意) | 32GB 以上が目安。重みの読み込みで WSL 2 が使える量 (既定はホストの半分) を超えたら `%UserProfile%\.wslconfig` の `[wsl2]` に `memory=24GB` などを書く |

## 4. GPU のメモリの使い方

vLLM は起動時に次の順で VRAM を使う。

1. 重みを置く: 約 20GB (4 ビットの本体約 17GB + 量子化していない画像・音声の読み取り部分と語彙の表。見積もり)
2. 見積もり用のダミーの入力 (320×240 のコマを `JUDGE_MAX_IMAGES` 枚 + モデルが受け取れる最長 (300 秒) の音声 1 本) で、計算に一時的に使う量を測る
3. CUDA graph を作る (`JUDGE_ENFORCE_EAGER=1` なら作らない)
4. VRAM 全体 × `JUDGE_GPU_MEMORY_UTILIZATION` までの残りを、会話の履歴 (KV キャッシュ) に使う。1 トークン約 96KB (48 層 × KV ヘッド 4 × 128 次元 × K と V × bf16) なので、32,768 トークンで約 3.2GB

1 回の問い合わせの長さ (見積もり): 1 コマ (320×240) 約 80 トークン、音声 1 秒約 12.5 トークン。2 案を 1 秒 1 コマで渡すと、91 秒の曲で約 1.6 万トークン、120 秒の曲で約 2.1 万トークン。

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
modal deploy src/judge/serve/modal_app.py                     # サーバーを置く。URL (https://...modal.run) が出る
curl -H "Authorization: Bearer $JUDGE_API_KEY" https://<URL>/v1/models   # 確認
```

- 問い合わせがあると GPU が起動し、5 分間問い合わせがなければ止まる。止まっているあいだは GPU の料金はかからない。
- 止まった状態からの最初の問い合わせは、起動 (重みの読み込みとコンパイル) を待つので数分かかる。`client.py` の待ち時間は 600 秒。先に `curl https://<URL>/health` を叩いて起こしておくとよい。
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
| 1 回の審査 | 1 件 10 秒前後と見ている (未計測)。750 ペア × 順番を入れ替えて 2 回 = 1,500 回で約 4 時間、約 $8 |
| 起動 | 止まった状態からの起動ごとに数分ぶん。最後の問い合わせのあと 5 分ぶん |
| 重みの取得 | CPU だけ。1 回 |

## 10. 確認状況

- 確かめたこと: 起動コマンドの組み立てと API キーの検査 (`tests/judge/test_serve.py`)、Dockerfile と `launch.py` の vLLM の版の一致、ポートを 127.0.0.1 にだけ公開していること、Modal のアプリ定義の読み込み (modal 1.7.1)、`docker compose config`。vLLM 0.35.0 が `Qwen3OmniMoeForConditionalGeneration` を thinker として読むこと (vLLM のテストと対応表)。
- **未確認**: 実際の GPU での起動、VRAM の量、1 回の審査の時間、AWQ 4 ビット版の MoE が L40S (sm_89) と RTX 50 系 (sm_120) で動くこと、音声 (mp3 など) を送れること、Modal で 1 回の問い合わせ (base64 で数 MB〜十数 MB) が通ること、Docker のイメージのビルド。
