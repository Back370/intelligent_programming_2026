# データモデル (受け渡しファイルの正本)

> 処理 ①〜⑤ の間で受け渡す JSON ファイルの**正本**。Notion「パラメータ」ページの内容に、2026-12-14 の決定 (ログの `human` 削除、frame-1 の追加) を反映したもの。
> 各ファイルには `schema_version` を付けて固定する。項目を変えるときは**版を上げ、そのファイルを読む人全員で合意**する (`task_split.md` §5)。
> JSON Schema は `schemas/` に置く (PLAT-02)。

---

## 0. 共通方針

| 項目 | 決まり |
|---|---|
| 文字コード | UTF-8。JSON のキーは英語の snake_case |
| 曲の識別子 | `song_id`: 音声ファイルの SHA-1 の先頭 12 文字 |
| 実行の識別子 | `run_id`: `YYYYMMDD-HHMMSS-<4桁の乱数>` (例: `20261214-153012-a1b2`) |
| 時刻 | 秒 (小数 3 桁)。小節・拍は 0 始まりの整数 |
| 正規化値 | 0〜1 の相対値 (曲内の 5〜95 パーセンタイルで正規化)。小数 3 桁 |
| 置き場所 | `data/<song_id>/brief.json`, `curves.json` / `data/<song_id>/<run_id>/` に実行ごとのファイル / ログは `logs/YYYYMMDD.jsonl` |
| Git | `data/` と `logs/` は commit しない |

### 版の一覧

| 版 | ファイル | 書く人 | 読む人 | Notion からの変更 |
|---|---|---|---|---|
| `brief-1` | brief.json | 🅱 ① | 🅰 ②・④' | なし |
| (版なし) | curves.json | 🅱 ① | 🅱 ③・④ | なし |
| `cue-envelope-2` | cue.json (実行計画書) | 🅰 ② | 🅱 ③・④ | なし |
| `score-2` | score.json (採点結果) | 🅱 ④ + 🅰 ④'・報酬 | 🅰 報酬・ログ | なし |
| `log-3` | logs/YYYYMMDD.jsonl | 🅰 | 全員 | **`human` を削除** (log-2 → log-3) |
| `cat-v1` | clip_catalog.json | 🅱 | 🅰 ② / 🅱 ③ | なし |
| `frame-1` | frames.json | 🅱 ③ | 🅲 ⑤ | **新規 (案)** |

---

## 1. brief.json (① → ②・④') 🅱

extract_params.py で出力する。曲の区間表。

```json
{
  "schema_version": "brief-1",
  "song_id": "3f2a9c1b7d4e",
  "analyzer": {"method": "librosa", "version": "extract_params-0.3"},
  "duration_sec": 91.0, "bpm": 128.04, "time_signature": "4/4",
  "n_bars": 49, "bar_sec": 1.874,
  "sections": [
    {"id": "s0", "label": "intro", "bars": [0, 7], "start_sec": 0.0, "end_sec": 15.0,
     "energy": 0.23, "trend": "flat", "low": 0.04, "high": 0.19, "brightness": 0.25, "density": 0.10}
  ]
}
```

| キー | 意味 |
|---|---|
| `label` | `intro` / `build` / `drop` / `break` / `verse` / `outro` |
| `bars` | `[開始, 終了]` (両端を含む小節番号) |
| `energy` | 盛り上がり 0〜1 (音量・低音・キックの合成) |
| `trend` | `rising` / `flat` / `falling` |
| `low` / `high` / `brightness` / `density` | 低音量・高音量・音の明るさ・手数 (0〜1) |

方策はこの区間の値を観測として使う。LLM 審査役には、曲の説明として文字で添えることがある (添えるかは JDG-02 で決める。`architecture.md` §5.1)。

---

## 2. curves.json (① → ③・④) 🅱

フレームごと (30fps) の値。配列の長さはすべて `ceil(duration_sec × fps)` にそろえる。

| キー | 内容 |
|---|---|
| `beats` / `downbeats` | 拍・小節頭 |
| `kick` / `snare` / `hihat` | 打楽器ごとの強さ |
| `low` / `mid` / `high` | 帯域ごとの音量 |
| `rms` | 音量 |
| `centroid` | 周波数の重心 (音の明るさ) |
| `onset` | 音の立ち上がり |
| `beat_phase` | 拍の中での位置 |

キューシートの `effects[].driver` に書けるのは `kick snare hihat low mid high rms beat_phase` のみ。

---

## 3. cue.json — 実行計画書 (② → ③・④) 🅰

中身の形式は `cue_sheet.schema.json` (version `"1.0"`) のまま。書き手が LLM から方策に変わったため、外枠だけを変えている。
`concept` と `intent` は方策が文章を書けないので、コードが区間の種類とエネルギーから定型文で埋める (例:「drop：最大エネルギー」)。

```json
{
  "schema_version": "cue-envelope-2",
  "song_id": "3f2a9c1b7d4e",
  "run_id": "20261214-153012-a1b2",
  "planner": "rl",
  "policy": {"algo": "MaskablePPO", "version": "ppo-v1", "checkpoint": "200k"},
  "catalog_version": "cat-v1",
  "cue_sheet": {"version": "1.0", "concept": "...", "global": {}, "sections": []}
}
```

| キー | 意味 |
|---|---|
| `planner` | `rl` / `random` / `rule` (比較実験の基準) |
| `policy` | 方策の種類と版。`random` / `rule` のときは `algo` に方策名を書く |

---

## 4. score.json — 採点結果 (④・④' → 報酬・ログ) 🅱 + 🅰

ルール部分は rule_eval.py の出力そのまま (🅱)。🅰 が `llm_judge` と `reward` を追記する。

```json
{
  "schema_version": "score-2",
  "scoring_version": "w-v2",
  "song_id": "3f2a9c1b7d4e",
  "run_id": "20261214-153012-a1b2",
  "hard_ok": true,
  "pass": true,
  "total": 0.924,
  "metrics": {"sync": 0.845, "arc": 0.885, "variety": 0.984, "calm": 1.0, "exposure": 1.0,
              "flash_rate_max": 0.5, "lag_ms": 0.0},
  "issues": [
    {"section": "s2", "metric": "sync", "value": 0.24, "target": ">=0.70",
     "note": "盛り上がる区間なのに、映像の変化が拍とそろっていません（キック一致率 5%、最も反応している音は hihat）"}
  ],
  "sections": [
    {"id": "s2", "label": "drop", "music_rel_energy": 1.0, "visual_intensity": 0.75, "sync": 0.82,
     "calm": 1.0, "flash_max": 0.5, "reactivity": {"kick": 0.73, "snare": 0.4, "hihat": 0.12, "low": 0.6, "high": 0.3, "rms": 0.78}}
  ],
  "timeline": [
    {"bar": 16, "start_sec": 29.99, "music_energy": 1.0, "visual_intensity": 0.76,
     "hit_precision": 1.0, "hit_recall": 1.0, "cuts": 0, "cut_allow": 2.5, "flash_per_sec": 0.5}
  ],
  "llm_judge": {"judge_version": "judge-v1", "mode": "pairwise", "score": 0.68,
                "criteria": {"mood_fit": 0.7, "story": 0.6, "freshness": 0.75}, "reason": "..."},
  "reward": {"rule": 0.924, "llm": 0.68, "alpha": 0.7, "value": 0.851, "source": "real"}
}
```

| キー | 意味 |
|---|---|
| `hard_ok` | 門番 (構成・点滅) を通過したか。`false` なら報酬は 0 |
| `pass` | 合格 (門番を通過、かつ `total` ≥ 0.65、かつ各指標 ≥ 0.40) |
| `issues` | 人が読む診断。差し戻しは廃止したが、デバッグと検証に使う |
| `sections[].reactivity` | 区間ごとに、映像がどの音に反応しているか (相関) |
| `timeline` | 小節ごとの曲のエネルギー・映像の強さ・キック一致率・切替回数・点滅回数 |
| `reward.source` | `real` (本物の評価) / `proxy` (軽量版ルール評価 + 報酬モデル) |

指標の重みと計算方法は [`architecture.md`](architecture.md) §6。

---

## 5. ログ (JSONL、1 エピソード = 1 行) 🅰 — `log-3`

log-2 から `human` (M5GO のボタン評価) を削除した版。ボタン評価は記録しない (2026-12-14 決定)。

```json
{"schema_version":"log-3","ts":"2026-12-14T15:30:12+09:00","run_id":"20261214-153012-a1b2",
 "song_id":"3f2a9c1b7d4e","phase":"rollout","episode":10342,
 "planner":"rl","policy":{"version":"ppo-v1","checkpoint":"200k"},
 "scoring_version":"w-v2","judge_version":"judge-v1","catalog_version":"cat-v1",
 "cue_sheet":{"...":"..."},"score":{"...":"採点結果まるごと"}}
```

| キー | 意味 |
|---|---|
| `phase` | `rollout` (学習中の試行) / `eval` (評価用の曲で採点) / `judge` (LLM の比較データ集め) / `live` (本番) |
| `scoring_version` / `judge_version` / `catalog_version` | どの版の評価・審査・素材カタログで採点したか。比較実験の再現に使う |

目視評価 (HUM-01) の結果はログに入れず、別の表で管理する (`testing.md` §5)。

---

## 6. clip_catalog.json — 素材カタログ 🅱 — `cat-v1`

ループ素材 1 本ごとの説明書きの一覧。次の 2 つに使う。LLM 審査役は映像そのものを見るので、カタログは読まない。

1. 方策の観測と行動マスク (素材の特徴量・点滅しやすさ)
2. レンダラの読み込みと、発表資料のクレジット一覧 (パス・ライセンス)

```json
{
  "id": "laser_sweep_01", "file": "clips/laser_sweep_01.mp4",
  "category": "laser", "tags": ["laser", "sweep", "beams"],
  "motion": 0.9, "brightness": 0.8, "flash": 0.4,
  "loop_bars": 2, "native_bpm": 120, "seamless": true, "resolution": [1920, 1080],
  "license": "CC0", "source": "ImmerGround", "credit": null
}
```

| キー | 付け方 |
|---|---|
| `category` | 手で付ける: `tunnel` / `kaleidoscope` / `geometric` / `laser` / `circle` / `glitch` / `particles` / `strobe` |
| `tags` | 手で付けるか、VLM に数フレーム見せて付けさせる |
| `motion` / `brightness` / `flash` | 自動: オプティカルフローの平均・平均輝度・輝度の急変の頻度 (`rule_eval.py` と同じ計算) |
| `loop_bars` / `native_bpm` | 素材の長さと配布元の想定 BPM から計算 |
| `seamless` | 自動: 最初と最後のフレームの差が小さいか |
| `license` / `source` / `credit` | 配布元の表記を写す。CC BY は `credit` 必須。M5GO には表示せず、**発表資料に載せる** (CAT-02) |

- `file` は `dataset/` からの相対パス (素材は `dataset/clips/` に置き、Git に入れない)。

---

## 7. frames.json — JPEG フレームの一覧 (③ → ⑤) 🅱 → 🅲 — `frame-1` (新規・案)

Notion に定義がなかったため新しく追加する。B と C で合意して固定する (PLAT-03)。
JPEG は 1 フレーム 1 ファイルで `data/<song_id>/<run_id>/frames/` に置き、frames.json はその一覧と時刻を持つ。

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

| キー | 意味 |
|---|---|
| `fps` | フレームレート。curves.json と同じ 30 |
| `width` / `height` | JPEG の大きさ (ピクセル)。M5-02 の測定で決める (上の値は M5GO の画面と同じ 320×240) |
| `jpeg_quality` | JPEG の画質 (1〜100)。M5-02 の測定で決める |
| `frames[].i` | フレーム番号 (0 始まり) |
| `frames[].t_sec` | 曲の頭からの時刻。PC の再生プログラムが音の再生位置に合わせて送る |
| `frames[].file` | JPEG ファイルの、frames.json からの相対パス |
| `frames[].bytes` | JPEG のバイト数。送る量の見積もりと受信側の検査に使う |

- PC から M5GO へは、1 フレームを「フレーム番号 (uint32、リトルエンディアン) + JPEG の長さ (uint32、リトルエンディアン) + JPEG のバイト列」で送る (`architecture.md` §7)。

---

## 8. ファイルの関係図

```
音声ファイル
   │ ①
   ├──▶ brief.json ───────┬──▶ ② 方策 ──▶ cue.json ──▶ ③ レンダラ ──┬──▶ frames.json ──▶ ⑤ M5GO
   │                       │                                         │
   │                       │                                         └──▶ 評価用の映像 (曲の音声つき)
   │                       │                                                    │
   └──▶ curves.json ───────┼─────────────────────────────────────▶ ④ ルール評価 ◀─┤
                           │                                           │         ▼
clip_catalog.json ─────────┴──▶ ② / ③                                  │    ④' LLM 審査役
                                                                       ▼         │
                                                                  score.json ◀───┘ ──▶ log-3 (JSONL)
```
