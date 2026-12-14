# CI / Lint / Format 設定 (案)

> Notion に定めがないため、すべて**案**。PLAT-01 (`task_split.md` §9) で決めて、この文書を確定版に更新する。
> テストの分け方は [`testing.md`](testing.md)。

---

## 1. ゴール

- 3 人の Python コードの書き方をそろえ、レビューで書式の指摘をしなくて済むようにする。
- 受け渡しファイルの形式のずれを、PR の時点で機械的に見つける。
- CI は**軽いテストだけ**を動かす。LLM・GPU・M5GO 実機・大きい素材が必要なテストはローカルで動かす。

---

## 2. ツール選定

| 用途 | ツール | 理由 |
|---|---|---|
| Python | 3.10 または 3.11 | **未定**。allin1 と sb3-contrib が動く版に合わせる |
| Lint + Format | ruff (`ruff check` / `ruff format`) | 1 つで Lint と整形ができ、速い |
| テスト | pytest | マーカーで重いテストを分けられる (`testing.md` §7) |
| スキーマ検証 | jsonschema | `schemas/` の JSON Schema で出力を検証する |
| CI | GitHub Actions | リポジトリが GitHub にある |
| M5GO 側 | CI の対象外 (Arduino) | 余裕があれば arduino-cli でビルドが通るかだけ確かめる |

---

## 3. `pyproject.toml` (要所)

```toml
[project]
name = "auto-vj"
requires-python = ">=3.10"

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
  "slow: 結合テスト・映像を作るテスト (CI では動かさない)",
  "llm: LLM を呼ぶテスト (CI では動かさない)",
  "device: M5GO 実機が必要なテスト (CI では動かさない)",
]
addopts = "-m 'not slow and not llm and not device'"
```

> `addopts` で重いテストを既定で除外する。動かすときは `pytest -m slow` のように指定する。

---

## 4. 依存ライブラリの分け方

| ファイル | 中身 | 使う場所 |
|---|---|---|
| `requirements.txt` | 全部 (librosa、allin1、gymnasium、sb3-contrib、LLM の呼び出しなど) | ローカル |
| `requirements-ci.txt` | ruff、pytest、jsonschema と、軽いテストに必要なものだけ | CI |

> allin1 や PyTorch のような重いライブラリを CI に入れると時間がかかるため、CI では import しないテストだけを動かす。

---

## 5. GitHub Actions

### 5.1 `.github/workflows/ci.yml`

```yaml
name: ci
on:
  pull_request:
    branches: [develop, main]
  push:
    branches: [develop]

jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements-ci.txt
      - run: ruff check .
      - run: ruff format --check .
      - run: pytest
```

### 5.2 スキーマの検証

`tests/test_schemas.py` で、次の 2 つを確かめる。

- `schemas/` の JSON Schema がすべて正しい形式である。
- `examples/` の手書きサンプル (cue_sheet_example.json など) が、対応するスキーマに合う。

### 5.3 Branch Protection (Web UI で設定)

- `main` と `develop` への直接の push を禁止する。
- CI が通ることと、1 人以上の承認をマージの条件にする。
- スキーマ (`schemas/*`) を変える PR は、そのファイルを読む人全員の承認をもらう (`task_split.md` §5)。

---

## 6. pre-commit (任意)

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.8.0
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
```

> `rev` は導入するときの最新版にそろえる。

---

## 7. ローカル開発のおすすめコマンド

```bash
ruff check --fix .        # Lint (直せるものは自動で直す)
ruff format .             # 整形
pytest                    # 軽いテストだけ
pytest -m slow            # 結合テスト・映像を作るテスト
pytest -m llm             # LLM を呼ぶテスト
```

---

## 8. .gitignore (主要)

```gitignore
# 素材 (既に設定済み)
/dataset
# 解析結果・実行ごとの出力
/data
# 学習ログ
/logs
# 学習済みの方策・報酬モデル
/models
__pycache__/
.venv/
# API キー
.env
```

> .gitignore では行の途中に `#` を書くとコメントにならないので、コメントは別の行に書く。

> API キーは `.env` に置き、commit しない。
