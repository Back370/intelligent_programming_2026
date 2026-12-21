知能プログラミング2026グループ課題

音楽ファイルを入れると、曲の展開に合わせて VJ 映像を自動で選び・加工し、M5GO の画面に流すシステム。
仕様と設計は [`docs/`](docs/) (入口は [`docs/spec.md`](docs/spec.md))。

## セットアップ

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv -r requirements.txt     # 全部 (重い)
uv pip install -p .venv -r requirements-ci.txt  # Lint とテストに要るものだけ
```

素材カタログ・レンダラ・プレビューには ffmpeg (ffprobe) も要る (macOS なら `brew install ffmpeg`)。

## よく使うコマンド

```bash
ruff check --fix . && ruff format .   # Lint と整形
pytest                                # 軽いテストだけ
python -m src.pipeline <音声ファイル> --planner rule
pytest -m slow                        # 映像や音を作る重いテスト (ffmpeg・opencv・librosa が要る)
```

段ごとに動かすとき (詳しくは [`docs/data_model.md`](docs/data_model.md)):

```bash
python -m src.extract.extract_params <音声ファイル>                    # ① → data/<song_id>/brief.json, curves.json
python -m src.policy.plan data/<song_id>/brief.json data/<song_id>/<run_id>/  # ② → cue.json
python -m src.render.render data/<song_id>/<run_id>/ --curves data/<song_id>/curves.json   # ③ → frames.json と JPEG
python -m src.eval.rule_eval data/<song_id>/<run_id>/ --curves data/<song_id>/curves.json        # ④ → score.json
python -m src.judge.judge data/<song_id>/ --audio <曲の音声> --base-url http://localhost:8000/v1 --model <モデル ID>  # LLM 審査役で案を比べる
modal deploy src/judge/serve/modal_app.py   # LLM 審査役のサーバーを Modal に置く (手元の GPU では docker compose。docs/judge_server.md)
python -m src.render.build_catalog    # 素材カタログ (dataset/clips/ → catalog/clip_catalog.json)
python -m src.eval.compare_lite data/ # 軽量版ルール評価と本物の比較
python -m src.eval.monitor data/ --lite  # 方策の出力の偏り・抜け穴の疑い
python -m src.policy.train_ppo data/ --steps 200000   # 方策の学習 → models/ppo-v1/<checkpoint>.zip (sb3-contrib が要る)
python -m src.policy.check_real models/ppo-v1/200k.zip data/  # 学習した方策を本物の評価で照合
python -m src.policy.plan data/<song_id>/brief.json data/<song_id>/<run_id>/ --planner rl --model models/ppo-v1/200k.zip
```

## Git に入れないファイルの置き場所

| 置き場所 | 中身 |
|---|---|
| `dataset/clips/` | VJ ループ素材 (mp4) |
| `data/<song_id>/` | 曲ごとの解析結果 (brief.json / curves.json) |
| `data/<song_id>/<run_id>/` | 実行ごとの出力 (cue.json / score.json / frames.json と JPEG) |
| `logs/YYYYMMDD.jsonl` | 学習ログ (log-3) |
| `models/` | 学習済みの方策・報酬モデル |
| `.env` | API キー (`JUDGE_API_KEY`。LLM 審査役のサーバーと呼ぶ側で同じキー) |
| Modal の Volume / Docker の Volume | LLM 審査役の重み (約 28GB) とコンパイル結果 (`docs/judge_server.md` §2) |
