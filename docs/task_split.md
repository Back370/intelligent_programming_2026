# タスク分割 (3人並列開発: 強化学習・映像・M5GO)

> 3人 (A = 裕人さん / B = Alia さん / C = 裕也さん) で並列に開発する前提で、**担当範囲・受け渡しファイル・ファイルの所有者**を最初に決め、待ち時間と Git Conflict を防ぐ。
> 元資料: Notion「知能プログラミング2026」の「企画書」「LLMと強化学習のタスク分割」「パラメータ」。受け渡しファイルの細かい項目は [`data_model.md`](data_model.md) を正とする。
> 決定事項 (2026-12-14): ⑤ M5GO は B から C に移す / M5GO のボタン評価は記録しない (ログの `human` も削除) / 音は PC で鳴らす / 素材のクレジットは発表資料に載せる。

---

## 1. 担当割当 (Big Picture)

| 担当 | 主担当 | 主担当横断 | 主な納品物 |
|---|---|---|---|
| **🅰 裕人さん (A)** | ② 方策 (強化学習の環境・PPO) / ④' LLM 審査役 / 報酬 | 報酬の合成とログ (JSONL)、パイプラインのつなぎ (`src/pipeline.py`) | 学習済み方策と、比較実験用のキューシート 4 方式 |
| **🅱 Alia さん (B)** | ① パラメータ抽出 / ③ レンダラ (素材合成・JPEG 化) / ④ ルール評価 | 素材カタログ (`clip_catalog.json`)、発表資料用のクレジット一覧 | JPEG フレームとルール評価 (本物・軽量版) |
| **🅲 裕也さん (C)** | ⑤ M5GO (受信・表示) | PC 側の再生プログラム (音を鳴らしながらフレームを送る)、本番デモの機材 | 音に合わせて M5GO に映像が出る仕組みと、デモ手順 |

> A は「**計画と学習**」、B は「**描画と採点**」、C は「**表示と本番**」。
> 第0段階で受け渡しファイルの形式を凍結し、以後は相手を待たずに進められるようにする。

---

## 2. ファイル所有権マップ (案)

> ◎=所有(編集主), ○=参照のみ可, △=PRレビュー必須(共有編集), ×=触らない
> 既存ファイル (extract_params.py など) はまだこのリポジトリにないため、取り込むときにこの配置にそろえる (PLAT-01)。

| パス | A | B | C | 共有ルール |
|---|:-:|:-:|:-:|---|
| `requirements.txt` / `pyproject.toml` | ◎ | △ | △ | ライブラリ追加は Issue で予告 → A が PR でまとめる |
| `.gitignore` | ◎ | △ | △ | `dataset/` `data/` `logs/` は commit しない |
| `docs/*.md` | △ | △ | △ | 編集はファイル単位で Issue に予約 |
| `schemas/brief.schema.json` / `schemas/curves.schema.json` | ○ | ◎ | ○ | 変更は版を上げて A と合意 |
| `schemas/cue_sheet.schema.json` (既存) / `schemas/cue_envelope.schema.json` | ◎ | ○ | × | 変更は版を上げて B と合意 |
| `schemas/score.schema.json` | △ | ◎ | × | ルール部分は B、`llm_judge` `reward` は A |
| `schemas/log.schema.json` | ◎ | ○ | × | A 専管 |
| `schemas/frame.schema.json` | ○ | △ | ◎ | B と C で合意 (PLAT-03) |
| `src/pipeline.py` | ◎ | △ | △ | ①→②→③→⑤ のつなぎ。各段の呼び出し 1 行だけを担当者が PR で足す |
| `src/extract/**` (extract_params.py 既存) | × | ◎ | × | |
| `src/policy/**` (validate_cue.py 既存) | ◎ | × | × | |
| `src/judge/**` (審査プロンプト含む) | ◎ | × | × | |
| `src/reward/**` | ◎ | × | × | |
| `src/render/**` | × | ◎ | × | |
| `src/eval/**` (rule_eval.py 既存) | × | ◎ | × | |
| `src/player/**` (PC 側の再生・送信) | × | × | ◎ | |
| `firmware/m5go/**` | × | × | ◎ | |
| `catalog/clip_catalog.json` | ○ | ◎ | × | A は観測と行動マスクに参照のみ |
| `examples/cue_sheet_example.json` (既存) | ◎ | △ | ○ | 手書きのテスト用キューシート |
| `tests/<担当フォルダ>/**` | 自分の分 | 自分の分 | 自分の分 | `src/` と同じ所有者 |
| `dataset/` (素材) / `data/<song_id>/` / `logs/` | — | — | — | Git に入れない。素材は `dataset/clips/` に置く |

---

## 3. インターフェース合意 (第0段階で凍結する契約)

> 並列に進めるために**最初に合意して凍結**する。各ファイルに `schema_version` を付け、変える場合は版を上げて関係者で合意する。
> 共通ルール: UTF-8 / キーは英語の snake_case / `song_id` は音声ファイルの SHA-1 の先頭 12 文字 / 時刻は秒 (小数 3 桁) / 小節・拍は 0 始まり / 正規化値は 0〜1 (曲内の 5〜95 パーセンタイル)。

### 3.1 受け渡しファイル一覧

| 版 | ファイル | 向き | 書く人 | 置き場所 |
|---|---|---|---|---|
| `brief-1` | brief.json (曲の区間表) | ① → ②・④' | B | `data/<song_id>/brief.json` |
| — | curves.json (30fps ごとの音の値) | ① → ③・④ | B | `data/<song_id>/curves.json` |
| `cue-envelope-2` | 実行計画書 (中身は cue_sheet.schema.json の version 1.0) | ② → ③・④ | A | `data/<song_id>/<run_id>/cue.json` |
| `score-2` | 採点結果 (ルール部分 + `llm_judge` + `reward`) | ④・④' → 報酬 | B + A | `data/<song_id>/<run_id>/score.json` |
| `log-3` | ログ (1 エピソード = 1 行) | 報酬 → ログ | A | `logs/YYYYMMDD.jsonl` |
| `cat-v1` | clip_catalog.json (素材 1 本ごとの説明) | B → ②・③ | B | `catalog/clip_catalog.json` |
| **`frame-1`** | **JPEG フレームの一覧 (新規)** | **③ → ⑤** | **B (出力) / C (受信)** | `data/<song_id>/<run_id>/frames.json` |

- curves.json の `effects[].driver` に書けるのは `kick snare hihat low mid high rms beat_phase` のみ。
- ログは Notion の `log-2` から `human` (ボタン評価) を削除して `log-3` とする。M5GO のボタン評価は記録しないため (2026-12-14 決定)。各ファイルの項目は [`data_model.md`](data_model.md) を正とする。
- 素材の `license` / `source` / `credit` は M5GO には表示せず、**発表資料のクレジット一覧**に使う (CAT-02)。

### 3.2 frame-1 (③ → ⑤、新規) — 案

```json
{
  "schema_version": "frame-1",
  "song_id": "3f2a9c1b7d4e",
  "run_id": "20261214-153012-a1b2",
  "fps": 30,
  "width": 320,
  "height": 240,
  "jpeg_quality": 70,
  "frames": [
    {"i": 0, "t_sec": 0.000, "file": "frames/000000.jpg", "bytes": 12034}
  ]
}
```

- JPEG は 1 フレーム 1 ファイルで `data/<song_id>/<run_id>/frames/` に置く。
- `width` / `height` / `jpeg_quality` は M5-02 の測定結果で決める (上の値は M5GO の画面と同じ大きさの例)。
- `t_sec` は曲の頭からの時刻。PC の再生プログラム (M5-05) が、音の再生位置に合わせてこの時刻のフレームを送る。

### 3.3 PC ↔ M5GO の通信 — 案

```text
PC (src/player) ──[Wi-Fi、TCP または WebSocket]──▶ M5GO (firmware/m5go、Arduino)
  1 フレーム = フレーム番号 (uint32) + JPEG の長さ (uint32) + JPEG のバイト列
  音は PC のスピーカーから鳴らす。PC 側で表示の遅れ (offset_ms) だけ前倒しして送る
```

---

## 4. 段階計画

### 第0段階 (準備, 並列開始前) — 全員参加 / A リード
- [A] リポジトリの骨格 (§2 のフォルダ・`requirements.txt`・`.gitignore`) を作る (PLAT-01)
- [A/B] 既存ファイル (extract_params.py / rule_eval.py / cue_sheet.schema.json / validate_cue.py / cue_sheet_example.json) を §2 の配置で取り込む (PLAT-01)
- [全員] §3 の受け渡しファイルを `schemas/` に置いて凍結 (PLAT-02)
- [B/C] frame-1 と通信方式の合意 (PLAT-03)
- [C] M5GO の Arduino の開発環境を用意し、画面に JPEG を出す (M5-01)

### 第1段階 (最後まで一度つなぐ) — 並列
| 担当 | 取組 |
|---|---|
| 🅰 | POL-01 gymnasium 環境 + 行動マスク / POL-02 ランダム方策・ルールベース方策でキューシートを出す |
| 🅱 | EXT-01 抽出の取り込み / CAT-01 素材カタログ / RND-01 キューシート → JPEG フレーム |
| 🅲 | M5-02 表示性能の測定 / M5-03 PC → M5GO の通信 / M5-04 30fps が出るかの判定と代替案 |
| 全員 | E2E-01 音声を入れたら M5GO に映像が出る |

### 第2段階 (評価をそろえる) — 並列
| 担当 | 取組 |
|---|---|
| 🅰 | JDG-01 LLM 審査役の環境とプロンプト / JDG-02 候補モデルと人の評価との一致率 (目安 70%。人どうしの一致率と比べる) / RWD-01 報酬の合成とログ |
| 🅱 | RND-02 音に合わせた加工 / EVL-01 本物の素材で rule_eval.py の閾値を調整 / EVL-02 軽量版ルール評価 (1 回数ミリ秒) |
| 🅲 | M5-05 PC で音を鳴らしながらフレームを送る再生プログラム / M5-06 音と表示のずれを ±33ms 以内に補正 |
| 全員 | HUM-01 10 曲 × 3 案を M5GO で流して目視評価し、α の初期値 (0.7) とルール評価の重みを確定 |

### 第3段階 (学習) — 並列
| 担当 | 取組 |
|---|---|
| 🅰 | RWD-02 報酬モデル / POL-03 MaskablePPO の学習と、2,000 エピソードごとの本物の評価との照合 |
| 🅱 | EVL-03 学習に使わない検証用の評価と、報酬の抜け穴 (同じ無難な選択の繰り返しなど) の監視 |
| 🅲 | M5-07 学習途中の方策の出力を M5GO で流し、目視確認の場を用意する / M5-08 本番デモの手順と機材 |

### 比較実験 (発表用) — 全員
- EXP-01: ランダム / ルールベース / 強化学習 (ルールのみ) / 強化学習 (ルール + LLM) の 4 方式を同じ評価用の曲で比べる
- CAT-02: 素材のクレジット一覧を発表資料に載せる

---

## 5. Conflict 回避ルール (運用)

ブランチ戦略は **`main` ← `develop` ← `feat/*`** の 3 層にする (`develop` は PLAT-01 (#2) で作成済み)。

1. **ブランチ命名**: `feat/<a|b|c>/<担当フォルダ>/<topic>` 例: `feat/c/player/jpeg-sender`
   - 修正は `fix/...`、ドキュメントは `docs/...`
   - **base は `develop`** (`main` はリリース時の PR でのみ更新)
2. **小さく頻繁に PR**: 1 PR 400 行以内を目安。途中のものは draft で出す。
3. **共有ファイルの変更は予告**: `requirements.txt` / `src/pipeline.py` / `schemas/*` を触る PR は Issue に「touching shared X」と書く。
4. **スキーマは版で管理**: `schema_version` を上げずに項目を変えない。版を上げる PR には、そのファイルを読む人全員のレビューを付ける。
5. **大きいファイルは commit しない**: 素材 (`dataset/`)・解析結果 (`data/`)・ログ (`logs/`)・学習済みモデルは Git に入れず、置き場所だけ README に書く。
6. **rebase before push**: `develop` を rebase で取り込んでから push する。
7. **週 1 回の同期**: 翌週に触る共有ファイルとスキーマの変更だけを宣言する。

---

## 6. 着手順依存グラフ

```
    [全員] スキーマ凍結 (PLAT-02) + frame-1 合意 (PLAT-03)
          ├─→ [A] 環境 + ランダム/ルール方策 (POL-01, 02) ─→ キューシート
          │                                                    │
          ├─→ [B] 抽出 + カタログ (EXT-01, CAT-01) ────────┐  │
          │                                                ▼  ▼
          │                                    [B] レンダラ (RND-01) ─→ フレーム
          │                                                              │
          └─→ [C] 表示・通信 (M5-01..04) ────────────────────────────────┴─→ E2E-01
```

> A は B のレンダラを待たず、`cue_sheet_example.json` と手書きの brief.json で環境を作れる。
> C は B のレンダラを待たず、テストパターン (数字のカウントアップ、拍に合わせて点滅する図形など) の frame-1 で表示と通信を作れる。

---

## 7. 「動作確認」最低ライン (DoD)

各 PR で以下が満たされていなければマージ不可:
- [ ] `pytest` が green
- [ ] 出力する JSON が `schemas/` のスキーマで検証できる
- [ ] スキーマを変えた場合は `schema_version` を上げ、読む人全員の承認がある
- [ ] 素材を足した場合は `license` / `source` / `credit` が埋まっている (CC BY は `credit` 必須)
- [ ] M5GO / 再生プログラムを変えた場合は、実機で測った fps と音とのずれを PR に書く
- [ ] PR description に「触った共有ファイル / 変えたスキーマ」を書く

---

## 8. 進捗ログ (実 merge ベース)

> §4 の段階計画は当初案。実際に `develop` に取り込まれた内容は本節を正とする。

| # | 段階 | 内容 | Owner | merge 日 | PR |
|---|---|---|---|---|---|
| 0 | bootstrap | README / .gitignore | — | 2026-12-14 | (initial commit) |
| 1 | 第0段階 | PLAT-01 リポジトリの骨格・CI / PLAT-02 の A 担当分 (cue_sheet / cue_envelope / log のスキーマ、validate_cue.py) | A | 2026-12-15 | #2 |
| 2 | 第1段階 | POL-01 gymnasium 環境と行動マスク | A | 2026-12-16 | #3 |
| 3 | 第1段階 | POL-02 ランダム方策・ルールベース方策と cue.json の書き出し (#4 は `feat/a/policy/env` にマージされたため、#5 で develop に取り込む) | A | — | #4, #5 |

---

## 9. 残作業 issue ブレイクダウン (issue 駆動 / 1 issue = 1 PR)

> issue ID は `分類-NN` 形式。PLAT=共通、POL=方策、JDG=LLM審査役、RWD=報酬、EXT=抽出、CAT=素材カタログ、RND=レンダラ、EVL=ルール評価、M5=M5GO・再生、E2E/HUM/EXP=全員。
> **Owner は推奨担当**。手が空いた人が他の issue を取ってもよい (§2 の所有権マップに沿う範囲で)。

### 9.1 第0段階

| # | タイトル | Owner | Blocked by | Blocks | 状態 |
|---|---|---|---|---|---|
| PLAT-01 | リポジトリの骨格 + `develop` ブランチ + 既存ファイルの取り込み | A (+B) | — | 全部 | 完了 (#2)。B の既存ファイルの取り込みは EXT-01 / EVL-01 で行う |
| PLAT-02 | `schemas/` に brief / curves / cue-envelope / score / log / catalog を置いて凍結 | 全員 (A リード) | PLAT-01 | 第1段階すべて | A 担当分 (cue_sheet / cue_envelope / log) は完了 (#2)。score は A が書いて B のレビュー待ち (#6)。brief / curves / catalog は未着手 |
| PLAT-03 | frame-1 と PC ↔ M5GO の通信方式の合意 | B + C | M5-02, M5-03 の初回測定 | RND-01, M5-05 | 未着手 |

### 9.2 第1段階

#### 方策 (A)

| # | タイトル | Owner | Blocked by | Blocks | 状態 |
|---|---|---|---|---|---|
| POL-01 | gymnasium 環境 (1 エピソード = 1 曲、1 ステップ = 4 小節、観測・MultiDiscrete 行動・行動マスク) | A | PLAT-02 | POL-02, POL-03 | 完了 (#3) |
| POL-02 | ランダム方策・ルールベース方策で cue-envelope-2 を出力 (`concept` / `intent` は定型文で埋める) | A | POL-01 | RND-01 の結合, EXP-01 | レビュー済み (#4)。develop への取り込み待ち (#5)。`rl` は POL-03 |

#### 抽出・素材・レンダラ (B)

| # | タイトル | Owner | Blocked by | Blocks | 状態 |
|---|---|---|---|---|---|
| EXT-01 | extract_params.py (完成済み) を取り込み、brief.json / curves.json の出力をスキーマで検証 | B | PLAT-02 | POL-01 の実データ化 | 未着手 |
| CAT-01 | 素材カタログ: 素材集め、`category` / `tags` 付け、`motion` / `brightness` / `flash` / `seamless` の自動計算 | B | PLAT-01 | POL-01 (行動マスク), RND-01 | 未着手 |
| RND-01 | キューシート → JPEG フレーム (frame-1) を書き出すレンダラ | B | PLAT-03, CAT-01 | E2E-01 | 未着手 |

#### M5GO・再生 (C)

| # | タイトル | Owner | Blocked by | Blocks | 状態 |
|---|---|---|---|---|---|
| M5-01 | M5GO の開発環境 (Arduino) の用意と、画面への JPEG 表示 | C | — | M5-02, M5-03 | 未着手 |
| M5-02 | 表示性能の測定: 解像度・JPEG の画質ごとの、展開して描く時間と fps | C | M5-01 | PLAT-03, M5-04 | 未着手 |
| M5-03 | PC → M5GO の通信 (Wi-Fi の TCP / WebSocket) を試し、JPEG を 30fps で送ったときの遅延と取りこぼしで選ぶ | C | M5-01 | PLAT-03, M5-05 | 未着手 |
| M5-04 | 30fps が出るかの判定と代替案 (解像度・画質を下げる / fps を下げる / 素材ごとのフレームを M5GO に保存し、PC からは素材と位置だけ送る) | C | M5-02, M5-03 | M5-05 | 未着手 |

#### 全員

| # | タイトル | Owner | Blocked by | Blocks | 状態 |
|---|---|---|---|---|---|
| E2E-01 | 音声を入れたら M5GO に映像が出る (`src/pipeline.py` で ①→②→③→⑤ を通す) | A + B + C | POL-02, RND-01, M5-04 | 第2段階 | 未着手 |

### 9.3 第2段階

| # | タイトル | Owner | Blocked by | Blocks | 状態 |
|---|---|---|---|---|---|
| JDG-01 | LLM 審査役: 候補モデルを動かす環境 (ローカルは vLLM + Qwen3-Omni の 4 ビット版) と、審査プロンプト (曲と 2 案の映像を渡して比較、順番を入れ替えて 2 回) | A | PLAT-02, RND-01 | JDG-02 | プロンプトと比較・勝率のコードはレビュー中 (#19)。本物のモデルでの確認は NVIDIA の GPU か API キーの用意待ち |
| JDG-02 | 候補モデルと人の比較評価との一致率を比べて、審査役を決める (人どうしの一致率も測る。目安 70%) | A | JDG-01, HUM-01 | RWD-02 | 未着手 |
| RWD-01 | 報酬の合成 (α × ルール + (1−α) × LLM、門番違反は 0) と score への追記、log-3 の書き出し | A | PLAT-02 | POL-03 | レビュー中 (#6)。環境に渡す報酬関数は EVL-02・RWD-02 のあとで作る |
| RND-02 | 音に合わせた加工 (キックで明るさ・拡大率、高音で色ずらし。`effects[].driver` を反映) | B | RND-01 | — | 未着手 |
| EVL-01 | rule_eval.py を本物の素材で作った映像 (M5GO に送るのと同じ解像度・画質の JPEG) で閾値調整 | B | RND-01 | EVL-02, HUM-01 | 未着手 |
| EVL-02 | 軽量版ルール評価 (キューシート + 素材カタログだけで推定、1 回数ミリ秒) | B | EVL-01 | POL-03 | 未着手 |
| M5-05 | PC の再生プログラム: 音を鳴らし、再生位置に合わせて frame-1 のフレームを送る | C | PLAT-03, M5-04 | M5-06, HUM-01 | 未着手 |
| M5-06 | 音と表示のずれを測り、送信の前倒し量 (offset_ms) を決めて ±33ms 以内にする | C | M5-05 | HUM-01, M5-08 | 未着手 |
| HUM-01 | 10 曲 × 3 案を M5GO で流して目視評価し、α とルール評価の重みを確定 | 全員 | E2E-01, M5-06 | JDG-02, POL-03 | 未着手 |

### 9.4 第3段階・比較実験

| # | タイトル | Owner | Blocked by | Blocks | 状態 |
|---|---|---|---|---|---|
| RWD-02 | 報酬モデル (LLM 評価の速い代わり) | A | JDG-02 | POL-03 | 未着手 |
| POL-03 | MaskablePPO の学習 (まず 200k ステップ) + 2,000 エピソードごとに 20 件を本物の評価で照合 | A | RWD-01, RWD-02, EVL-02 | EXP-01 | α = 1 (ルールのみ) の学習・照合と `planner=rl` はレビュー中 (#18)。本物の曲での学習と、α < 1 (RWD-02 待ち) が残り |
| EVL-03 | 検証用の評価と、報酬の抜け穴の監視 | B | POL-03 (途中結果) | EXP-01 | 未着手 |
| M5-07 | 学習途中の方策の出力を M5GO で流して目視確認できるようにする | C | M5-06, POL-03 (途中結果) | EVL-03 | 未着手 |
| M5-08 | 本番デモの手順書と機材 (M5GO・PC・スピーカー・ネットワークの予備) | C | M5-06 | EXP-01 | 未着手 |
| EXP-01 | 比較実験: 4 方式を同じ評価用の曲で比べた表を作る | 全員 | POL-03, M5-08 | 発表 | 未着手 |
| CAT-02 | 素材のクレジット一覧を clip_catalog.json から作り、発表資料に載せる | B | CAT-01 | 発表 | 未着手 |

---

## 10. PR 依存グラフ

```
PLAT-01 ─► PLAT-02 ──┬──► POL-01 ─► POL-02 ───────────────┐
                     ├──► EXT-01                           │
                     └──► CAT-01 ─┐                        ▼
M5-01 ─► M5-02 ─┬─► PLAT-03 ──────┴─► RND-01 ─────────► E2E-01
         M5-03 ─┤                                          │
                └─► M5-04 ─────────────────────────────────┘
                                                           │
           ┌───────────────────────────────────────────────┘
           ▼
  第2段階:  RND-02 / EVL-01 ─► EVL-02      M5-05 ─► M5-06 ─► HUM-01 ─► JDG-02
            JDG-01 / RWD-01
  第3段階:  RWD-02 ─► POL-03 ─► EVL-03 / M5-07      M5-08
  比較実験: EXP-01 / CAT-02
```

### Critical path (= 比較実験に必須の最短経路)

```
PLAT-01 ─► PLAT-02 ─► POL-01 ─► POL-02 ─► E2E-01 ─► HUM-01 ─► JDG-02 ─► RWD-02 ─► POL-03 ─► EXP-01
                                             ▲          ▲
                       RND-01 ───────────────┘          │
                       M5-04 ─► M5-05 ─► M5-06 ─────────┘
```

HUM-01 (目視評価で α を決める) は M5GO で流して評価するため、C の M5-06 (音とのずれの補正) が間に合わないと学習の開始 (POL-03) が遅れる。

### 並列化のしどころ

- 第0段階のうちに C は M5-01〜03 を始められる (受け渡しファイルに依存しない)
- 第1段階で A の POL 系列、B の EXT・CAT・RND 系列、C の M5 系列は完全に並列
- A の RWD-01 は第1段階の途中からでも始められる (score.json の形式だけに依存)。JDG-01 のうちモデルを動かす環境づくりは、ルール評価のテスト動画などで先に始められる。審査プロンプトの調整は RND-01 の映像ができてから

### Conflict 警戒ポイント

| ファイル | 触る issue | 調停案 |
|---|---|---|
| `src/pipeline.py` | E2E-01, M5-05, POL-03 | PLAT-01 で ①〜⑤ の呼び出し口を空関数で書き切る → 以後は各自の担当フォルダだけを編集する |
| `requirements.txt` | 全員 | append-only。A が週 1 回まとめて整理する |
| `schemas/*` | PLAT-02, PLAT-03 | 版を上げる PR だけが触る |

---

## 11. 未決事項

1. **M5GO の通信方式と、JPEG の解像度・画質**: M5-02〜03 の結果で決め、§3.2・§3.3 を更新する (開発環境は Arduino に決定済み)。
