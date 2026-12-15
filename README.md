知能プログラミング2026グループ課題

音楽ファイルを入れると、曲の展開に合わせて VJ 映像を自動で選び・加工し、M5GO の画面に流すシステム。
仕様と設計は [`docs/`](docs/) (入口は [`docs/spec.md`](docs/spec.md))。

## セットアップ

```bash
uv venv -p 3.11 .venv
uv pip install -p .venv -r requirements.txt     # 全部 (重い)
uv pip install -p .venv -r requirements-ci.txt  # Lint とテストに要るものだけ
```

## よく使うコマンド

```bash
ruff check --fix . && ruff format .   # Lint と整形
pytest                                # 軽いテストだけ
python -m src.pipeline <音声ファイル> --planner rule
```

## Git に入れないファイルの置き場所

| 置き場所 | 中身 |
|---|---|
| `dataset/clips/` | VJ ループ素材 (mp4) |
| `data/<song_id>/` | 曲ごとの解析結果 (brief.json / curves.json) |
| `data/<song_id>/<run_id>/` | 実行ごとの出力 (cue.json / score.json / frames.json と JPEG) |
| `logs/YYYYMMDD.jsonl` | 学習ログ (log-3) |
| `models/` | 学習済みの方策・報酬モデル |
| `.env` | API キー |
