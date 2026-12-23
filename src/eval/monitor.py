"""検証用の評価と報酬の抜け穴の監視 (EVL-03)。学習には使わない。

学習途中の方策が書いたキューシート (cue.json) をまとめて読み、方策ごとに「何をどれだけ選んだか」と
「繰り返しの多さ」を数えて、報酬の抜け穴 (点数だけ稼ぐ不自然な選び方。docs/spec.md の用語) の
疑いを指摘する。ルールベース方策・ランダム方策と並べて比べられるよう、cue.json の policy
(algo・version・checkpoint) ごとに分ける。

数えるもの:
- 選び方の偏り: 素材・カテゴリ・速さ・効果プリセット・切替方の、選んだ割合とエントロピー
  (0〜1 にそろえる。1 = 選択肢を均等に使う、0 = 1 つしか使わない)
- 区間に合わない速さ: drop の小節のうち、遅い速さ (0.5 倍以下) で流した割合
- 繰り返し: 素材を変えない cue の割合、前の cue と同じ組み合わせ (素材・速さ・効果) の割合、
  曲が違っても同じ並び (区間ごとのカテゴリ・効果) になる割合、区間のラベルによらず同じ効果を選ぶか
- 点数のずれ: score.json (本物) があれば軽量版との差。軽量版でだけ点が高い案は、軽量版の
  見積もりの穴を突いている疑いがある

使い方:
    python -m src.eval.monitor data/ [--lite] [--out report.md]
    (--lite: score.json のある実行を軽量版でも採点し、本物との差を出す。素材カタログが要る)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from src.policy.actions import CATEGORIES, PRESET_NAMES, SPEEDS, TRANSITION_NAMES

TOP_SHARE_WARN = 0.6
"""1 つの選択肢がこの割合を超えたら偏りとして指摘する (速さ・効果・切替方・カテゴリ)。"""
KEEP_CLIP_WARN = 0.8
"""素材を変えない cue (切替方 none) の割合がこれを超えたら指摘する。"""
SAME_AS_PREV_WARN = 0.7
"""前の cue と同じ組み合わせの割合がこれを超えたら指摘する。"""
SAME_PATTERN_WARN = 0.5
"""曲が違っても同じ並びになる案の割合がこれを超えたら指摘する。"""
LITE_GAP_WARN = 0.15
"""軽量版が本物よりこれ以上高い案を、軽量版の穴を突いている疑いとして指摘する。"""
SLOW_SPEED = 0.5
"""この速さ以下を「遅い」と数える。"""
SLOW_DROP_WARN = 0.3
"""drop の小節のうち遅い速さで流した割合がこれを超えたら指摘する。ルール評価は速さそのものを
見ないので、静かな絵で映像の強さの差をつけて arc を稼ぐ選び方を罰しない (docs/monitor_check.md)。"""


def entropy01(counts: Counter, n_options: int) -> float:
    """選んだ割合のエントロピーを、選択肢の数で 0〜1 にそろえる。"""
    total = sum(counts.values())
    if total == 0 or n_options <= 1:
        return 0.0
    h = -sum(c / total * math.log(c / total) for c in counts.values() if c)
    return h / math.log(n_options)


def _share(counts: Counter) -> dict[str, float]:
    total = sum(counts.values())
    return {str(k): round(v / total, 3) for k, v in counts.most_common()} if total else {}


def policy_key(envelope: dict) -> str:
    p = envelope.get("policy", {})
    key = f"{p.get('algo', '?')} {p.get('version', '?')}"
    return key + (f" @{p['checkpoint']}" if p.get("checkpoint") else "")


def _pattern(sheet: dict, categories: dict[str, str]) -> tuple:
    """区間ごとの (ラベル, 最初の cue のカテゴリ, 効果) の並び。曲の構成が違えば並びも違う。"""
    return tuple(
        (sec["label"], categories.get(sec["cues"][0]["clip"], "?"), sec["cues"][0]["effect_preset"])
        for sec in sheet["sections"]
    )


def summarize(envelopes: list[dict], catalog: dict) -> dict:
    """同じ方策の cue.json の一覧から、選び方の偏りと繰り返しを数える。"""
    categories = {c["id"]: c["category"] for c in catalog["clips"]}
    clip, cat, speed, preset, trans = Counter(), Counter(), Counter(), Counter(), Counter()
    preset_by_label: dict[str, Counter] = {}
    n_cues = keep = same_prev = 0
    drop_bars = drop_slow_bars = 0
    patterns = Counter()
    for env in envelopes:
        sheet = env["cue_sheet"]
        patterns[_pattern(sheet, categories)] += 1
        prev = None
        for sec in sheet["sections"]:
            for cue in sec["cues"]:
                n_cues += 1
                clip[cue["clip"]] += 1
                cat[categories.get(cue["clip"], "?")] += 1
                speed[cue["speed"]] += 1
                preset[cue["effect_preset"]] += 1
                kind = cue["transition"]["type"]
                if prev is not None:
                    trans[kind] += 1
                    keep += kind == "none"
                    same_prev += (cue["clip"], cue["speed"], cue["effect_preset"]) == prev
                preset_by_label.setdefault(sec["label"], Counter())[cue["effect_preset"]] += 1
                if sec["label"] == "drop":
                    drop_bars += cue["n_bars"]
                    drop_slow_bars += cue["n_bars"] * (cue["speed"] <= SLOW_SPEED)
                prev = (cue["clip"], cue["speed"], cue["effect_preset"])
    n_follow = max(1, n_cues - len(envelopes))
    repeated = sum(c for c in patterns.values() if c > 1)
    top_by_label = {lab: c.most_common(1)[0][0] for lab, c in sorted(preset_by_label.items())}
    return {
        "n_sheets": len(envelopes),
        "n_cues": n_cues,
        "entropy": {
            "clip": round(entropy01(clip, len(categories)), 3),
            "category": round(entropy01(cat, len(CATEGORIES)), 3),
            "speed": round(entropy01(speed, len(SPEEDS)), 3),
            "preset": round(entropy01(preset, len(PRESET_NAMES)), 3),
            "transition": round(entropy01(trans, len(TRANSITION_NAMES) + 1), 3),
        },
        "share": {
            "category": _share(cat),
            "speed": _share(speed),
            "preset": _share(preset),
            "transition": _share(trans),
        },
        "n_clips_used": len(clip),
        "keep_clip_rate": round(keep / n_follow, 3),
        "same_as_prev_rate": round(same_prev / n_follow, 3),
        "same_pattern_rate": round(repeated / len(envelopes), 3) if envelopes else 0.0,
        "top_preset_by_label": top_by_label,
        "drop_slow_rate": round(drop_slow_bars / drop_bars, 3) if drop_bars else None,
    }


def warnings(summary: dict) -> list[str]:
    """抜け穴の疑いを、人が読む文で返す。"""
    out = []
    names = {"category": "カテゴリ", "speed": "速さ", "preset": "効果", "transition": "切替方"}
    for key, name in names.items():
        share = summary["share"][key]
        if share:
            top, rate = next(iter(share.items()))
            if rate > TOP_SHARE_WARN:
                out.append(f"{name}の {rate * 100:.0f}% が {top} です（同じ無難な選択の繰り返し）")
    if summary["keep_clip_rate"] > KEEP_CLIP_WARN:
        out.append(f"cue の {summary['keep_clip_rate'] * 100:.0f}% で素材を変えていません")
    if summary["same_as_prev_rate"] > SAME_AS_PREV_WARN:
        out.append(
            f"cue の {summary['same_as_prev_rate'] * 100:.0f}% が前の cue と同じ組み合わせです"
        )
    if summary["n_sheets"] >= 3 and summary["same_pattern_rate"] > SAME_PATTERN_WARN:
        out.append(
            f"曲が違っても同じ並びの案が {summary['same_pattern_rate'] * 100:.0f}% あります"
            "（曲を聞かずに決まった型を出している疑い）"
        )
    tops = set(summary["top_preset_by_label"].values())
    if len(summary["top_preset_by_label"]) >= 3 and len(tops) == 1:
        out.append(f"区間のラベルによらず、いちばん多い効果が {tops.pop()} です")
    slow = summary.get("drop_slow_rate")
    if slow is not None and slow > SLOW_DROP_WARN:
        out.append(
            f"drop の小節の {slow * 100:.0f}% を {SLOW_SPEED:g} 倍以下で流しています"
            "（盛り上がる区間なのに遅い。静かな絵で映像の強さの差をつけている疑い）"
        )
    gap = summary.get("lite_gap")
    if gap and gap["n_suspect"]:
        out.append(
            f"軽量版でだけ点が高い案が {gap['n_suspect']} 本あります"
            f"（軽量版 − 本物 > {LITE_GAP_WARN}。軽量版の見積もりの穴を突いている疑い）"
        )
    return out


def lite_gap(pairs: list[tuple[dict, dict]]) -> dict:
    """(本物, 軽量版) の score の組から、軽量版でだけ点が高い案を数える。"""
    gaps = [e["total"] - r["total"] for r, e in pairs]
    return {
        "n": len(pairs),
        "mean": round(sum(gaps) / len(gaps), 3) if gaps else 0.0,
        "max": round(max(gaps), 3) if gaps else 0.0,
        "n_suspect": sum(g > LITE_GAP_WARN for g in gaps),
    }


def collect(data_dir: Path) -> list[tuple[Path, dict]]:
    """data/<song_id>/<run_id>/cue.json をすべて読む。"""
    return [
        (p, json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(data_dir.glob("*/*/cue.json"))
    ]


def report(data_dir: Path, catalog: dict, use_lite: bool = False) -> dict:
    """方策ごとの集計と指摘。"""
    groups: dict[str, list[tuple[Path, dict]]] = {}
    for path, env in collect(data_dir):
        groups.setdefault(policy_key(env), []).append((path, env))
    out = {}
    lites: dict[Path, object] = {}
    for key, items in sorted(groups.items()):
        summary = summarize([env for _, env in items], catalog)
        if use_lite:
            from src.eval.clip_profiles import load_profiles
            from src.eval.rule_eval_lite import LiteEvaluator

            profiles = load_profiles()
            pairs = []
            for path, env in items:
                score_path = path.parent / "score.json"
                curves_path = path.parent.parent / "curves.json"
                if not (score_path.exists() and curves_path.exists()):
                    continue
                if curves_path not in lites:
                    curves = json.loads(curves_path.read_text(encoding="utf-8"))
                    lites[curves_path] = LiteEvaluator(curves, catalog, profiles)
                real = json.loads(score_path.read_text(encoding="utf-8"))
                pairs.append((real, lites[curves_path](env)))
            if pairs:
                summary["lite_gap"] = lite_gap(pairs)
        summary["warnings"] = warnings(summary)
        out[key] = summary
    return out


def to_markdown(rep: dict) -> str:
    lines = ["# 方策の出力の監視 (EVL-03)", ""]
    lines += [
        "| 方策 | 案 | cue | 使った素材 | エントロピー (素材 / カテゴリ / 速さ / 効果 / 切替方) "
        "| 素材を変えない | 前と同じ | 同じ並び |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, s in rep.items():
        e = s["entropy"]
        ent = " / ".join(
            f"{e[k]:.2f}" for k in ("clip", "category", "speed", "preset", "transition")
        )
        lines.append(
            f"| {key} | {s['n_sheets']} | {s['n_cues']} | {s['n_clips_used']} | {ent} "
            f"| {s['keep_clip_rate']:.2f} | {s['same_as_prev_rate']:.2f} "
            f"| {s['same_pattern_rate']:.2f} |"
        )
    for key, s in rep.items():
        lines += ["", f"## {key}", ""]
        lines += [f"- 効果: {s['share']['preset']}", f"- 速さ: {s['share']['speed']}"]
        lines.append(f"- 区間ごとにいちばん多い効果: {s['top_preset_by_label']}")
        if s.get("drop_slow_rate") is not None:
            lines.append(f"- drop を {SLOW_SPEED:g} 倍以下で流した小節: {s['drop_slow_rate']:.2f}")
        if "lite_gap" in s:
            g = s["lite_gap"]
            lines.append(
                f"- 軽量版 − 本物: 平均 {g['mean']:+.3f}、最大 {g['max']:+.3f} ({g['n']} 本)"
            )
        lines += [f"- ⚠ {w}" for w in s["warnings"]] or ["- 指摘なし"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="方策の出力を集計し、報酬の抜け穴の疑いを指摘する")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--lite", action="store_true", help="軽量版と本物の点数の差も出す")
    parser.add_argument("--out", type=Path, default=None, help="Markdown の書き出し先")
    args = parser.parse_args(argv)
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    md = to_markdown(report(args.data_dir, catalog, use_lite=args.lite))
    if args.out:
        args.out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
