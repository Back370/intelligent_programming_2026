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
| 置き場所 | `data/<song_id>/brief.json`, `curves.json` / `data/<song_id>/<run_id>/` に実行ごとのファイル / ログは `logs/YYYYMMDD.jsonl` / 学習 1 回ごとの記録は `logs/train/<run_id>-<version>/` / 実行の記録は `data/<song_id>/<run_id>/trace/` (§5.2) |
| Git | `data/` と `logs/` は commit しない |

### 版の一覧

| 版 | ファイル | 書く人 | 読む人 | Notion からの変更 |
|---|---|---|---|---|
| `brief-1` | brief.json | 🅱 ① | 🅰 ② | なし |
| `curves-2` | curves.json | 🅱 ① | 🅰 ②・報酬 / 🅱 ③・④ | **版を付けた** (Notion では版なし)。`curves-2` で `drop_hits` を追加 (`curves-1` もそのまま読める) |
| `cue-envelope-2` | cue.json (実行計画書) | 🅰 ② | 🅱 ③・④ | なし |
| `score-2` | score.json (採点結果) | 🅱 ④ + 🅰 報酬 | 🅰 報酬・ログ | なし |
| `log-3` | logs/YYYYMMDD.jsonl | 🅰 | 全員 | **`human` を削除** (log-2 → log-3) |
| `cat-v1` | clip_catalog.json | 🅱 | 🅰 注文・② / 🅱 ③ | なし |
| `theme-1` | theme.json (注文を素材のタグに訳したもの) | 🅰 注文 (LLM) | 🅰 ② | **新規** (2026-12-23)。注文があるときだけ作る |
| `frame-1` | frames.json | 🅱 ③ | 🅲 ⑤ | **新規 (案)** |

---

## 1. brief.json (① → ②) 🅱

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

- `n_bars` は `ceil((duration_sec − bar_offset_sec) / bar_sec)` (最後の小節は途中で曲が終わってよい。`bar_offset_sec` は curves.json)。区間は曲の頭から隙間なく並び、最後の区間は `n_bars - 1` で終わる。
- スキーマは `schemas/brief.schema.json`、例は `examples/brief_example.json` (`examples/cue_sheet_example.json` と同じ区切り)。

`src/extract/extract_params.py` が音声ファイルから brief.json と curves.json を同時に作る (`src/pipeline.py` の `extract()` から呼ぶ)。書き出す前にスキーマと区間のつじつまを検査し (`src/extract/check.py`)、通らなければ書かずに止める。

```bash
python -m src.extract.extract_params <音声ファイル> [--data-dir data]   # → data/<song_id>/brief.json, curves.json
```

- テンポは曲の途中で変わらないと見なす。拍の位置は ±10ms ほど、小節の頭は「スネアが 2・4 拍目に乗る」ことと「区間の変わり目は小節の頭にある」ことから決める。
- 区間の種類は、区間のエネルギーと前後の並びから規則で付ける (最初と最後の静かな区間は intro / outro、上がっていって次がもっと高ければ build、曲の最大に近ければ drop、低ければ break、残りは verse)。
- allin1 は使わない (macOS で入れにくいため)。本物の曲で区間の推定が外れるときは、変わり目の探し方と種類の付け方の規則を直す。
- 本物の曲は Git に入れられないので、テストには拍・小節・区間の答えが分かっている合成曲 (`src/extract/synth_song.py`) を使う。

方策はこの区間の値を観測として使う。

---

## 2. curves.json (① → ②・③・④) 🅱 — `curves-2`

フレームごと (30fps) の値。配列の長さはすべて `n_frames` = `ceil(duration_sec × fps)` にそろえる。
Notion では版がなかったが、出力するファイルにはすべて版を書く決まり (`spec.md` §6) なので `curves-1` を付けた。🅱 の ③・④ のほか、🅰 の ② 方策 (観測の小節ごとの盛り上がりと打楽器の強さ) と学習中の報酬 (軽量版ルール評価) が読む。

```json
{
  "schema_version": "curves-2", "song_id": "3f2a9c1b7d4e",
  "fps": 30, "duration_sec": 91.0, "n_frames": 2730, "bar_offset_sec": 0.312,
  "drop_hits": [{"bar": 24, "sec": 44.91}],
  "beats": [1, 0, 0, ...], "downbeats": [1, 0, 0, ...],
  "kick": [0.92, 0.61, ...], "snare": [...], "hihat": [...],
  "low": [...], "mid": [...], "high": [...], "rms": [...], "centroid": [...], "onset": [...],
  "beat_phase": [0.0, 0.071, ...]
}
```

| キー | 内容 |
|---|---|
| `bar_offset_sec` | 0 番の小節の頭の時刻 (0 以上 `bar_sec` 未満)。小節 b (b ≥ 1) は `bar_offset_sec + b × bar_sec` から始まる。それより前 (弱起や無音) は 0 番の小節に含める。キューシートは小節番号と `bar_sec` しか持たないので、③・④ はこれで小節の時刻を求める |
| `drop_hits` | drop の区間で、低音が入る時刻が小節の頭とずれているもの。③ と ④ は、`bar` から始まる cue の切替を `sec` に合わせる。小節番号・区間・拍は変えない。ずれが小さいか、低音の変化がはっきりしない drop は入れない (`src/extract/drop_hit.py`)。`curves-1` にはなく、その場合は今までどおり小節の頭で切り替える |
| `beats` / `downbeats` | 拍・小節頭。そのフレームに拍 (小節の頭) があれば 1、なければ 0 |
| `kick` / `snare` / `hihat` | 打楽器ごとの強さ (0〜1) |
| `low` / `mid` / `high` | 帯域ごとの音量 (〜200Hz / 200〜2,000Hz / 2,000Hz〜、0〜1) |
| `rms` | 音量 (0〜1) |
| `centroid` | 周波数の重心 (音の明るさ、0〜1) |
| `onset` | 音の立ち上がり (0〜1) |
| `beat_phase` | 拍の中での位置。拍の頭で 0、次の拍の直前で 1 に近づく (1 は含まない) |

`beats` / `downbeats` 以外の値は、曲内の 5〜95 パーセンタイルで 0〜1 に正規化し、小数 3 桁にする (`beat_phase` を除く)。
スキーマは `schemas/curves.schema.json`、例は `examples/curves_example.json` (2 秒の短い曲)。

キューシートの `effects[].driver` に書けるのは `kick snare hihat low mid high rms beat_phase` と、レンダラが計算する `cue_phase` (cue の頭で 0、終わりで 1 に近づく) / `bar_phase` (小節の頭で 0、終わりで 1 に近づく) / `const` (いつも 1)。

---

## 3. cue.json — 実行計画書 (② → ③・④) 🅰

中身の形式は `cue_sheet.schema.json` (version `"1.0"`) のまま。書き手が LLM から方策に変わったため、外枠だけを変えている。
`concept` と `intent` は方策が文章を書けないので、コードが区間の種類とエネルギーから定型文で埋める (例:「drop：最大エネルギー」)。注文があるときは、`concept` の頭に注文の文を書く (例:「注文「海っぽく」。intro：静かな立ち上がり → …」)。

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
| `policy` | 方策の種類と版。`random` / `rule` のときは `algo` に方策名を書く (`{"algo": "rule", "version": "rule-v1", "checkpoint": null}`) |
| `catalog_version` | 素材カタログに `catalog_version` が書いてあればその値、なければ `cat-v1` |

`src/policy/plan.py` が方策を 1 曲ぶん動かして書き出す (`src/pipeline.py` の `plan()` から呼ぶ)。書き出す前に validate_cue.py で検査し、通らなければ書かずに止める。

```bash
python -m src.policy.plan data/<song_id>/brief.json data/<song_id>/<run_id>/ --catalog catalog/clip_catalog.json --planner rule
```

`rl` (学習した方策) のときは `--model models/<version>/<checkpoint>.zip` を渡す。`policy` は `{"algo": "MaskablePPO", "version": "<version>", "checkpoint": "<checkpoint>"}` になる (パスのフォルダ名とファイル名)。

### 3.1 cue_sheet の中身 (version `1.0`)

スキーマは `schemas/cue_sheet.schema.json`、手書きの例は `examples/cue_sheet_example.json`。
`cues[]` の 1 件が強化学習の 1 ステップ (1 フレーズ = 4 小節) に当たり、行動 (素材 × 速さ × 効果プリセット × 切替方) をそのまま書く。

```json
{
  "version": "1.0",
  "concept": "intro：静かな立ち上がり → build：だんだん高まる → drop：最大エネルギー → ...",
  "global": {"fps": 30, "bpm": 128.04, "bar_sec": 1.874, "n_bars": 49},
  "sections": [
    {"id": "s2", "label": "drop", "bars": [16, 31], "intent": "drop：最大エネルギー",
     "candidates": ["laser_sweep_01", "strobe_hit_01", "glitch_burst_01", "tunnel_accel_01", "geometric_grid_01", "laser_sweep_02"],
     "cues": [
       {"bar": 16, "n_bars": 4, "clip": "laser_sweep_01", "speed": 1, "effect_preset": "drop_full",
        "effects": [{"type": "brightness", "driver": "kick", "amount": 0.6},
                    {"type": "zoom", "driver": "kick", "amount": 0.3},
                    {"type": "rgb_shift", "driver": "high", "amount": 0.4}],
        "transition": {"type": "cut", "beats": 0}}
     ]}
  ]
}
```

| キー | 意味 |
|---|---|
| `global` | brief.json から写す曲全体の値。`fps` は 30 |
| `sections[]` | brief.json の `sections` と同じ順・同じ区切り (`id` / `label` / `bars`) |
| `sections[].intent` | 区間の狙い。区間の種類とエネルギーから定型文で埋める |
| `sections[].candidates` | その区間で選べる素材の id (最大 6 本)。行動の「素材」はこの並びの番号 |
| `cues[].bar` / `n_bars` | 始まりの小節と、続く小節数。区間の頭から隙間なく並べる。区間の終わりで 4 小節に満たなければ短くてよい |
| `cues[].clip` | 素材の id (`candidates` のどれか) |
| `cues[].speed` | 素材の再生速度 `0.25` / `0.5` / `1` / `2`。素材の想定 BPM を曲の BPM に合わせたうえでの倍率 |
| `cues[].effect_preset` | 効果プリセットの名前 (方策が選ぶ 19 種類のどれか)。ログと報酬モデルの入力に使う |
| `cues[].effects[]` | プリセットを展開した中身。**レンダラはこちらを見て描く**。`type` は `brightness` / `zoom` / `rgb_shift` / `hue_shift` / `strobe` / `mono` / `invert` / `mirror` / `split` / `rotate` / `pixelate` / `feedback`、`driver` は curves.json の値 (§2 の 8 種類) かレンダラが計算する `cue_phase` / `bar_phase` / `const`、`amount` は 0〜1 |
| `cues[].transition` | この cue に入るときの切替方 `{"type", "beats"}`。`type` は `cut` / `crossfade` / `wipe` / `glitch`、前の cue と同じ素材を続けるとき (と曲の最初) は `none`。`beats` は cue の頭から数えた切替の拍数で、`none` と `cut` は 0。方策は `crossfade` / `wipe` を 2 拍、`glitch` を 1 拍で書く |

効果プリセット 19 種類の中身 (`src/policy/actions.py`)。並びの番号が行動の値になるので、学習を始めたあとは並びを変えない (足すときは末尾に足し、方策を学習し直す)。

| `effect_preset` | `effects[]` (`type` / `driver` / `amount`) |
|---|---|
| `plain` | なし |
| `slow_hue` | hue_shift / rms / 0.2 |
| `kick_pulse` | brightness / kick / 0.4 |
| `bass_glow` | brightness / low / 0.5 |
| `kick_zoom` | zoom / kick / 0.4 |
| `high_shift` | rgb_shift / high / 0.4 |
| `build_zoom` | zoom / beat_phase / 0.3、brightness / kick / 0.3 |
| `drop_full` | brightness / kick / 0.6、zoom / kick / 0.3、rgb_shift / high / 0.4 |
| `snare_strobe` | strobe / snare / 0.5、rgb_shift / high / 0.3 |
| `kick_strobe` | strobe / kick / 0.6、brightness / kick / 0.4 |
| `split_grow` | split / cue_phase / 1.0、zoom / kick / 0.3、brightness / kick / 0.6 (小節ごとに 1→2×2→3×3→4×4) |
| `split_beat` | split / bar_phase / 1.0、brightness / kick / 0.6 (拍ごとに 1→2×2→3×3→4×4、小節の頭で戻る) |
| `mono_kick` | mono / const / 1.0、brightness / kick / 0.6、zoom / kick / 0.3 |
| `mono_fade` | mono / cue_phase / 1.0、hue_shift / rms / 0.2 (4 小節かけて色が抜ける) |
| `mirror_spin` | mirror / const / 1.0、rotate / cue_phase / 1.0、brightness / kick / 0.3 (回る万華鏡) |
| `mirror_snare` | mirror / snare / 1.0、brightness / kick / 0.6、zoom / kick / 0.3 |
| `invert_snare` | invert / snare / 1.0、brightness / kick / 0.6、zoom / kick / 0.3 |
| `pixel_snare` | pixelate / snare / 0.8、brightness / kick / 0.6、rgb_shift / high / 0.3 |
| `feedback_trail` | feedback / const / 0.8、hue_shift / cue_phase / 0.5、brightness / kick / 0.3 |

ルールベース方策 (`src/policy/baselines.py`) は、区間の種類ごとの並び (`LABEL_PRESETS`) からフレーズ (4 小節) ごとに順に替える。intro / build / outro は区間の頭から並びの順に (build は後ろほど強い演出)、ほかは曲の頭から数えたフレーズの番号で回す。点滅の上限で選べなければ並びの次を使い、直前と同じものは避ける。

構成の制約は `src/policy/validate_cue.py` で検査する (門番の「構成」)。

- 区間と cue は曲の頭から隙間なく並び、`n_bars` でちょうど終わる (切替は必ず小節の頭)
- 素材は区間の `candidates` から選ぶ。素材カタログを渡すと、候補がカタログにあるかも確かめる
- 同じ素材は最低 2 小節続ける (区間の終わりの短い cue は、前と同じ素材を `none` で続ければよい)

```bash
python -m src.policy.validate_cue data/<song_id>/<run_id>/cue.json --brief data/<song_id>/brief.json --catalog catalog/clip_catalog.json
```

### 3.2 theme.json — 注文を素材のタグに訳したもの (注文 → ②) 🅰 — `theme-1`

利用者の注文の文と、LLM がそれを訳した素材のタグ。注文 (`--order`) があるときだけ、cue.json と同じ `data/<song_id>/<run_id>/` に書く。② 方策は、候補 6 本をこのタグに寄せる (`architecture.md` §5.2)。

```json
{
  "schema_version": "theme-1",
  "order": "海の中にいるような感じにして。人は出さないで",
  "use": ["waves", "coral", "bubbles"],
  "avoid": ["figure", "face"],
  "catalog_version": "cat-v1",
  "translator": {
    "model": "qwen2.5:7b-instruct", "prompt": "order-v1",
    "image": "海、水中、波、珊瑚、泡。人はなし", "dropped": ["sea", "fish"]
  }
}
```

| キー | 意味 |
|---|---|
| `order` | 利用者が書いた注文の文 |
| `use` | 注文に合うタグ。付いている素材を候補に寄せる。空なら寄せない |
| `avoid` | 注文で断られたタグ。付いている素材を候補から外す |
| `catalog_version` | タグを選んだ素材カタログの版 |
| `translator` | 訳した LLM のモデルと指示文の版、思い浮かべた物 (`image`)、カタログにないので捨てた語 (`dropped`)。手で書いたときは `null` |

- `use` と `avoid` は、素材カタログにあるタグだけ。読むとき (`src/theme/order.py` の `load_theme`) に確かめ、ないタグがあれば止める。
- LLM を使わず、手で書いてもよい。
- スキーマは `schemas/theme.schema.json`、例は `examples/theme_example.json`。

```bash
python -m src.theme.order "海っぽく" data/<song_id>/<run_id>/                       # → theme.json (手元の Ollama で訳す)
python -m src.policy.plan data/<song_id>/brief.json data/<song_id>/<run_id>/ --theme data/<song_id>/<run_id>/theme.json
python -m src.pipeline <音声ファイル> --order "海っぽく"                               # 全体を通すときはこれだけ
```

---

## 4. score.json — 採点結果 (④ → 報酬・ログ) 🅱 + 🅰

ルール部分は rule_eval.py の出力そのまま (🅱)。🅰 が `reward` を追記する。

> LLM 審査役をやめたので (2026-12-23、`architecture.md` §5.3)、**`llm_judge` は書かず、`reward` は `{"llm": null, "alpha": 1.0}` になる**。形式 (score-2) は変えていない。下の例とキーの説明は、審査役を試したときの記録として残す。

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
| `metrics.lag_ms` | 映像全体の遅れ (正 = 映像が遅い)。キックとの相関が弱い (映像がキックに反応していない) ときは 0 |
| `issues[].metric` | `sync` / `arc` / `calm` / `exposure` / `flash_rate_max` / `structure` (構成の検査) |
| `sections[]` | キューシートの区間ごと (区間の順)。`music_rel_energy` (曲の相対エネルギー)・`visual_intensity` (映像の強さ)・`sync`・`calm`・`flash_max` (1 秒あたりの点滅の最大) |
| `sections[].reactivity` | 区間ごとに、映像がどの音に反応しているか (相関、−1〜1)。`kick` / `snare` / `hihat` は映像の変化の勢い、`low` / `high` / `rms` は映像の明るさ・強さとの相関 |
| `timeline[]` | 小節ごと (小節の順)。`music_energy`・`visual_intensity`・`hit_precision` (映像の変化の山のうち拍か裏拍に乗っている割合)・`hit_recall` (キックのうち映像の変化の山がある割合)・`cuts` (切替の回数)・`cut_allow` (許容)・`flash_per_sec` |
| `llm_judge.score` | 同じ曲の他の案に対する勝率 (0〜1)。`criteria` に書けるのは `mood_fit` / `story` / `freshness` だけ |
| `reward.rule` / `reward.llm` | 合成に使った `total` と `llm_judge.score`。α = 1 (ルールのみ) のときと、門番を通らず審査役に見せなかったときは `llm` を `null` にする |
| `reward.penalty` | drop を遅く (0.5 倍以下で) 流した分の減点 (小数 3 桁)。減点がなければ書かない (`architecture.md` §6.2) |
| `reward.bonus` | drop の強い小節ほど速く流した分の加点 (小数 3 桁)。加点がなければ書かない (`architecture.md` §6.2) |
| `reward.value` | α × `rule` + (1 − α) × `llm` − `penalty` + `bonus` (小数 3 桁、0〜1 に収める)。`hard_ok` が `false` なら 0 |
| `reward.source` | `real` (本物の評価) / `proxy` (軽量版ルール評価) |

指標の重みと計算方法は [`architecture.md`](architecture.md) §6。

スキーマは `schemas/score.schema.json`、例は `examples/score_example.json`。

`reward` は `src/reward/combine.py` で合成し、`src/reward/record.py` で score.json に書き込む (ログへの追記も同時に行う。§5)。

使い方 (④):

```bash
python -m src.eval.rule_eval data/<song_id>/<run_id>/ --curves data/<song_id>/curves.json
# → data/<song_id>/<run_id>/score.json (ルール部分。スキーマの検査を通したものだけ書く)
```

コードからは `src.eval.rule_eval.score_run(run_dir, curves_path)`。映像を測るのに opencv-python を使う。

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
| `phase` | `rollout` (学習中の試行) / `eval` (評価用の曲で採点) / `judge` (LLM の比較データ集め。もう使わない) / `live` (本番) |
| `scoring_version` / `judge_version` / `catalog_version` | どの版の評価・審査・素材カタログで採点したか。比較実験の再現に使う |

目視評価 (HUM-01) の結果はログに入れず、別の表で管理する (`testing.md` §5)。

`src/reward/log.py` が cue.json と score.json から 1 行を作り、`logs/YYYYMMDD.jsonl` (`ts` の日付) に追記する。`planner` / `policy` / `catalog_version` / `cue_sheet` は cue.json から、`scoring_version` は score.json から、`judge_version` は score.json の `llm_judge` から写す (`llm_judge` がなければ `null`。審査役をやめたので、これからは `null`)。2 つのファイルの `song_id` / `run_id` が違えば止め、log-3 と score-2 のスキーマを通らなければ書かない。

1 回の実行 (`data/<song_id>/<run_id>/`) ぶんを、報酬の書き込みとあわせて 1 コマンドで行える。

```bash
python -m src.reward.record data/<song_id>/<run_id>/ --phase eval [--alpha 1.0] [--source real] [--episode N]
```

### 5.1 judge.jsonl — LLM 審査役の比較結果 (1 組 = 1 行) 🅰 — もう使わない

> 審査役と報酬モデルをやめて (2026-12-23)、書いていたコードも消した (2026-12-24)。`data/` に残っている記録を読むための説明として残す。

報酬モデル (RWD-02) の学習データにするため、審査役 (`src/judge/judge.py`) が 2 案を比べた結果を、曲ごとに `data/<song_id>/judge.jsonl` に 1 行ずつ残していた。log-3 は 1 エピソード (1 案) = 1 行で、2 案の組と勝ち負けを書く場所がないため、別のファイルにした。読むのは A だけだったので、`schema_version` は付けていない。

```json
{"ts":"2026-12-20T15:30:12+09:00","judge_version":"1a2b3c4d@Qwen/Qwen3-Omni-30B-A3B-Instruct",
 "run_a":"20261220-150000-aaaa","run_b":"20261220-150000-bbbb",
 "winner":"A","criteria":{"mood_fit":"A","story":"tie","freshness":"B"},
 "reasons":["...","..."],"order_consistent":true}
```

| キー | 意味 |
|---|---|
| `winner` / `criteria` | `A` は `run_a`、`B` は `run_b` が良い。順番を入れ替えた 2 回の判定が割れたら `tie` |
| `reasons` | 1 回目 (`run_a` を A にした) と 2 回目 (`run_b` を A にした) の理由。2 回目の理由の A・B は入れ替わっている |
| `order_consistent` | 2 回の判定の `winner` がそろったか。`false` の割合が 30% を超えたら、審査役は判定できていないとみなす (`judge_design.md` §5.2) |

案ごとの勝率は、同じ曲の案のすべての組を比べてから score.json の `llm_judge` に書いていた。

### 5.2 trace/ — 実行の記録 (音声の解析から映像の出力まで) 🅰

成果物 (brief.json / curves.json / cue.json / frames.json) には結果しか残らないので、「なぜその値になったか」を `data/<song_id>/<run_id>/trace/` に残す。あとで人や AI が処理を振り返ってデバッグするためのもの。`src/trace.py` が書き、`src/pipeline.py` は毎回残す (`--no-trace` で切る)。各段を単独で動かすときは `--trace <フォルダ>` で残す。他の段は読まないので、`schema_version` は付けていない。

| ファイル | 中身 |
|---|---|
| `run.json` | 入力と設定 (`meta`)、Git のコミットと未コミットの変更の有無、段ごとの時間と状態 (`stages`)、できたファイル (`outputs`)、全体の状態 (`running` / `done` / `failed` / `interrupted`)。落ちたときは `error` と `traceback`。各ファイルの読み方 (`guide`) も入れる |
| `order.jsonl` | 注文 (`--order`) があるときだけ。LLM の答えそのまま、選んだタグ、捨てた語 |
| `extract.jsonl` | ① テンポの推定と折り返し、拍の並びの探索結果、小節の頭の決め方 (スネアと音量の段差の点数)、正規化の範囲 (curves.json は正規化後の値しか持たないため)、小節ごとの特徴・盛り上がり・変わり具合、区間の変わり目の候補と選んだ・外した理由、区間の種類を付けた理由 |
| `plan.jsonl` | ② 注文のタグ、区間ごとの素材の候補 (合わなさの内訳と、注文による増減つき)、ステップごとの状態・行動マスク・観測 (名前つき)・選んだ行動・できた cue・報酬。ルールベースは選んだ理由、学習した方策は各次元の確率と状態の価値 |
| `render.jsonl` | ③ cue ごとのフレームの範囲・素材の進む速さ、フレームごとの素材のフレーム番号・切替の進み・効果ごとの driver の値と強さ・合わせた加工の量・点滅ガードが抑えたか・JPEG の大きさ・平均輝度、評価用の映像を作った ffmpeg の結果 |

どの行にも `t` (記録を始めてからの秒) と `event` (出来事の名前) がある。数は小数 4 桁に丸める。大きさは 3 分の曲で `render.jsonl` が 3MB ほど。

---

## 6. clip_catalog.json — 素材カタログ 🅱 — `cat-v1`

ループ素材 1 本ごとの説明書きの一覧。次の 3 つに使う。

1. 方策の観測と行動マスク (素材の特徴量・点滅しやすさ)
2. 注文を訳すときのタグの一覧と、注文に合う素材を探す手がかり (`tags`、§3.2)
3. レンダラの読み込みと、発表資料のクレジット一覧 (パス・ライセンス)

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
| `tags` | 手で付ける (英語の小文字の 1 語)。注文 (§3.2) はこのタグで素材を探すので、**映っている物・色・形を漏れなく付けるほど、注文が効く** |
| `motion` / `brightness` / `flash` | 自動: オプティカルフローの平均・平均輝度・輝度の急変の頻度 (`rule_eval.py` と同じ計算) |
| `loop_bars` / `native_bpm` | 素材の長さと配布元の想定 BPM から計算 |
| `seamless` | 自動: 最初と最後のフレームの差が小さいか |
| `license` / `source` / `credit` | 配布元の表記を写す。CC BY は `credit` 必須。M5GO には表示せず、**発表資料に載せる** (CAT-02) |

- ファイル全体は `{"catalog_version": "cat-v1", "clips": [上の 1 本ぶんを素材の数だけ]}` の形。
- `id` は英小文字・数字・`_` だけ。`file` は `dataset/` からの相対パス (素材は `dataset/clips/` に置き、Git に入れない)。
- `flash` は 0〜1 ではなく、**等速で再生したときの 1 秒あたりの点滅の回数** (方策は 速さ × `flash` で点滅を見積もる。`src/policy/actions.py`)。
- `motion` は素材ごとのオプティカルフローの平均を、カタログの中の順位で 0〜1 にした値 (方策は区間の `energy` と比べるので、0〜1 に散らばっているほうがよい)。
- `change` はフレーム間の輝度の差の平均を、同じく順位で 0〜1 にした値。軽量版ルール評価 (EVL-02) が映像の強さを見積もるのに使う。方策は使わないので、スキーマでは省略できる。
- 特徴量はすべて、出力と同じ 30fps で取り出して測る (60fps の素材でも、等速で再生したときの出力 1 フレームあたりの値になる)。
- スキーマは `schemas/clip_catalog.schema.json`、例は `examples/clip_catalog_example.json`。

`src/render/build_catalog.py` が `dataset/clips/` の mp4 を読んで特徴量を計算し、手で付けたカテゴリ・タグ (`catalog/clip_labels.json`) と配布元のライセンス表記を合わせて書き出す。特徴量は M5GO に映すのと同じく、中央を 4:3 に切り抜いて 160×120 に縮小し、30fps で取り出して測る。素材を入れ替えたら、軽量版ルール評価の分布の表 (`rule_eval_lite.py` の `FLOW_BY_RANK` / `CHANGE_BY_RANK`) も `data/catalog_features.json` から作り直す。計算した値は `data/catalog_features.json` に残し、素材を足したときは新しい素材だけを測る。

```bash
python -m src.render.build_catalog --sheets data/contact_sheets   # 手で分類するための一覧画像 (1 行 = 1 本、4 コマ)
python -m src.render.build_catalog                                # → catalog/clip_catalog.json
```

- 素材を足すときは、一覧画像を見て `catalog/clip_labels.json` にカテゴリとタグを書いてから作り直す。ラベルのない素材があると止まる。
- 8 種類に当てはまらない、有機的・ゆっくりした絵 (液体・地形・人物・実写の風景) は `kaleidoscope` にまとめる (ルールベース方策が break に選ぶ、落ち着いた絵の分類)。
- 配布元の想定 BPM の記載がない素材は `native_bpm` を 120 とみなす (mantissa.xyz には記載がない)。
- 今の素材は mantissa.xyz の 127 本 (CC0。クレジットは任意だが、作者の希望に沿って `credit` に作者名を書く)。

発表資料に載せるクレジット一覧 (CAT-02) は、カタログから `src/render/credits.py` で作る。配布元・ライセンス・クレジットが同じ素材を 1 行にまとめ、CC BY の素材には改変の内容 (切り抜き・縮小・加工) を書く。

```bash
python -m src.render.credits                              # 全素材 → catalog/CREDITS.md
python -m src.render.credits --cues data/<song_id>/<run_id>/cue.json   # 発表で流す映像に使った素材だけ
```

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

- JPEG のファイル名はフレーム番号の 6 桁 (`frames/000000.jpg`)。`t_sec` は `i / fps` を小数 3 桁に丸めた値。フレームは 0 番から隙間なく、曲の長さぶん (`ceil(duration_sec × fps)` 枚) 並ぶ。
- スキーマは `schemas/frame.schema.json`、例は `examples/frames_example.json`。C の受信側の実装 (M5-03) や測定 (M5-02) で項目が足りなければ、版を上げて B と C で合意する。
`src/render/render.py` が cue.json・curves.json・素材カタログから JPEG と frames.json を書く (`src/pipeline.py` の `render()` から呼ぶ)。音声ファイルを渡すと、目視評価に使う評価用の映像 (`preview.mp4`、JPEG に曲の音声を重ねたもの) も書く。ルール評価は frames.json の JPEG をそのまま読む (M5GO に送るのと同じ解像度・画質で採点するため)。

```bash
python -m src.render.render data/<song_id>/<run_id>/ --curves data/<song_id>/curves.json [--audio 曲.wav] [--quality 70]
```

- 小節 b の頭のフレームは `round((bar_offset_sec + b × bar_sec) × 30)` (0 番の小節は 0 フレーム目から)。
- 素材は中央を 4:3 に切り抜いて縮小し、`speed × 曲の BPM / native_bpm` の速さで再生する。最後まで来たら頭に戻る。
- 前の cue と同じ素材が続くときは頭に戻さず続きから再生する。素材を変えるときは新しい素材を頭から再生する。
- 切替は cue の頭から `transition.beats` 拍の間、前の素材も進めながら混ぜる (`crossfade` は重ねる、`wipe` は左から塗り替える、`glitch` は横帯ごとに一度だけ切り替えて左右にずらす。帯を毎フレーム入れ替えると点滅になるため)。
- 合成曲 (113 秒) で 12.8 秒、JPEG は平均 14.9KB (320×240、画質 70)。

音に合わせた加工 (RND-02、`src/render/effects.py`) は、cue の `effects[]` を 1 つずつ、curves.json の `driver` の値 (0〜1) × `amount` の強さでかける (`--no-effects` で外せる)。

| `type` | 加工 (強さ 1 のとき) |
|---|---|
| `brightness` | 明るさを 2 倍にする |
| `zoom` | 中央を 1.5 倍に拡大する |
| `rgb_shift` | 赤を左、青を右に幅の 4% ずらす |
| `hue_shift` | 色相を 180 度回す |
| `strobe` | `driver` が 0.5 を下から超えたフレームで白く光らせ、すぐに消す。光らせる間隔は 0.4 秒以上空ける |
| `mono` | 色を抜いて白黒にする |
| `invert` | 強さ 0.5 以上で明暗と色を反転する (ネガ) |
| `mirror` | 強さ 0.25 以上で左半分を右に映し、0.5 以上で左上を 4 方向に映す (万華鏡) |
| `split` | 画面を n×n に分けて同じ絵を並べる。強さ 0.25 ごとに 1→2→3→4 |
| `rotate` | 中央で 180 度回す。はみ出た隅は折り返した絵で埋める |
| `pixelate` | 幅の 1/20 のブロックのモザイクにする |
| `feedback` | 前に出した絵を 1.04 倍・1.5 度回して重ね、明るい方を残す (残像が渦を巻いて育つ)。残り方は 1 フレームごとに 0.6〜0.93 倍 |

- 加工の順は、形 (split → mirror → rotate → zoom → pixelate) → 色 (rgb_shift → hue_shift → mono → invert → brightness) → feedback → strobe。分割してから鏡に映すので、増えた絵が万華鏡になる。
- 段階で変わる加工 (`split` / `mirror` / `pixelate` / `invert`) は、拍の頭でだけ段階を切り替え、次の拍まで保つ (拍の頭の前後 2 フレームの `driver` の最大で決める)。`driver` が減っていく途中で段階が下がると拍と関係ないところで絵が変わり、sync が下がるため (軽量版のルール評価で、ルールベース方策の sync が 0.82 から 0.50 に下がった)。
- `invert` は明暗が入れ替わるので、`strobe` と同じく行動マスクの点滅の見積もりに数える (`cue_phase` と `const` は cue の中で 1 回しか入れ替わらないので数えない)。

- 最後に点滅のガード (FlashGuard) をかける。出力するフレームを書き出すのと同じ画質の JPEG にして読み直し (ルール評価が読むのと同じ絵)、ルール評価と同じ数え方で点滅を数える。1 秒に 2 回を超えそうなフレームは前のフレームと混ぜて変化を抑える。素材そのものの点滅も抑えるので、門番の「点滅 1 秒 3 回以下」を映像の側でも守れる (ガードは余裕を持たせて 2 回で止める)。
- JPEG にする前の絵で数えると、多くのブロックが閾値ぎりぎりで変わる素材では JPEG の誤差だけで数がずれる。140 BPM の合成曲のルールベース方策で、ガードは 2 回に抑えたのに評価では 4 回/秒になり門番で落ちた。JPEG にした絵で数えるようにして 2 回/秒になった (1 曲 3,600 フレームで、JPEG にする手間はレンダの 1 割ほど)。

- PC から M5GO へは、1 フレームを「フレーム番号 (uint32、リトルエンディアン) + JPEG の長さ (uint32、リトルエンディアン) + JPEG のバイト列」で送る (`architecture.md` §7)。

---

## 8. ファイルの関係図

```
注文の文 (なくてもよい)
   │ LLM (clip_catalog.json のタグから選ぶ)
   └──▶ theme.json ───────┐
音声ファイル               │
   │ ①                    ▼
   ├──▶ brief.json ───▶ ② 方策 ──▶ cue.json ──▶ ③ レンダラ ──┬──▶ frames.json ──▶ ⑤ M5GO
   │                      ▲ ▲                      ▲         │         │
   └──▶ curves.json ──────┘ │                      │         │         ▼
              └─────────────┼──────────────────────┴─────────┼──▶ ④ ルール評価 ──▶ score.json ──▶ log-3 (JSONL)
clip_catalog.json ──────────┴──▶ ③                          │
                                                             └──▶ 評価用の映像 (曲の音声つき) ──▶ 人の目視評価
```
