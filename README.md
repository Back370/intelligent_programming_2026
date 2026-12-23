知能プログラミング2026グループ課題

音楽ファイルを入れると、曲の展開に合わせて VJ 映像を自動で選び・加工し、M5GO の画面に流すシステム。
「海っぽく」のように見たい絵を言葉で注文すると、選ぶ素材をその絵に寄せる。
仕様と設計は [`docs/`](docs/) (入口は [`docs/spec.md`](docs/spec.md))。

## セットアップ

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv -r requirements.txt     # 全部 (重い)
uv pip install -p .venv -r requirements-ci.txt  # Lint とテストに要るものだけ
```

素材カタログ・レンダラ・プレビューには ffmpeg (ffprobe) も要る (macOS なら `brew install ffmpeg`)。

言葉で注文するとき (`--order`) だけ、注文を訳す LLM が要る。手元で動かすなら [Ollama](https://ollama.com/) を使う (モデルは約 4.7GB、メモリも 6GB ほど使う)。

```bash
ollama serve                        # 立てたままにする (アプリ版なら起動するだけ)
ollama pull qwen2.5:7b-instruct     # 最初の 1 回だけ
```

## よく使うコマンド

```bash
ruff check --fix . && ruff format .   # Lint と整形
pytest                                # 軽いテストだけ
python -m src.pipeline <音声ファイル> --planner rule
python -m src.pipeline <音声ファイル> --order "海の中にいるような感じにして。人は出さないで"   # 言葉で注文する
pytest -m slow                        # 映像や音を作る重いテスト (ffmpeg・opencv・librosa が要る)
```

段ごとに動かすとき (詳しくは [`docs/data_model.md`](docs/data_model.md)):

```bash
python -m src.extract.extract_params <音声ファイル>                    # ① → data/<song_id>/brief.json, curves.json
python -m src.policy.plan data/<song_id>/brief.json data/<song_id>/<run_id>/  # ② → cue.json
python -m src.theme.order "海っぽく" data/<song_id>/<run_id>/            # 注文 → theme.json (手で書いてもよい)
python -m src.policy.plan data/<song_id>/brief.json data/<song_id>/<run_id>/ --theme data/<song_id>/<run_id>/theme.json   # ② 注文つき
python -m src.render.render data/<song_id>/<run_id>/ --curves data/<song_id>/curves.json   # ③ → frames.json と JPEG
python -m src.eval.rule_eval data/<song_id>/<run_id>/ --curves data/<song_id>/curves.json        # ④ → score.json
python -m src.theme.check             # 注文を訳す精度を測る (docs/order_check.md)
python -m src.render.build_catalog    # 素材カタログ (dataset/clips/ → catalog/clip_catalog.json)
python -m src.eval.compare_lite data/ # 軽量版ルール評価と本物の比較
python -m src.eval.monitor data/ --lite  # 方策の出力の偏り・抜け穴の疑い
python -m src.policy.train_ppo data/ --steps 200000   # 方策の学習 → models/ppo-v1/<checkpoint>.zip (sb3-contrib が要る)
python -m src.policy.check_real models/ppo-v1/200k.zip data/  # 学習した方策を本物の評価で照合
python -m src.policy.plan data/<song_id>/brief.json data/<song_id>/<run_id>/ --planner rl --model models/ppo-v1/200k.zip
python -m src.human.server data/human/<session>/  # 人の比較評価をブラウザでやる (準備は src.human.review prepare、testing.md §5.1)
```

LLM に映像を審査させる仕組み (`src/judge/`) は、2026-12-23 にやめた。動かし方と試した結果は、記録として [`docs/judge_server.md`](docs/judge_server.md) と [`docs/judge_check.md`](docs/judge_check.md) に残してある。

## Git に入れないファイルの置き場所

| 置き場所 | 中身 |
|---|---|
| `dataset/clips/` | VJ ループ素材 (mp4) |
| `data/<song_id>/` | 曲ごとの解析結果 (brief.json / curves.json) |
| `data/<song_id>/<run_id>/` | 実行ごとの出力 (theme.json / cue.json / score.json / frames.json と JPEG) |
| `logs/YYYYMMDD.jsonl` | 学習ログ (log-3) |
| `models/` | 学習済みの方策 |
| `.env` | 注文を訳す LLM のつなぎ先 (`ORDER_LLM_URL`・`ORDER_LLM_MODEL`・`ORDER_LLM_API_KEY`)。手元の Ollama をそのまま使うなら要らない。自動では読まないので、`set -a; source .env; set +a` で環境変数に入れる |
| Modal の Volume / Docker の Volume | やめた LLM 審査役の重み (約 28GB) とコンパイル結果。もう使わない (`docs/judge_server.md` §2) |
