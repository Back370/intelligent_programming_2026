"""軽量版ルール評価と本物のルール評価を比べる (EVL-02 の検証)。docs/testing.md §2.2。

本物の score.json がある実行 (data/<song_id>/<run_id>/) を集め、同じ cue.json を軽量版で採点して、
点数と指標ごとの相関・平均の差・合否の一致率を出す。学習中に「本物との照合」をするときにも使える。

使い方:
    python -m src.eval.compare_lite data/ [--catalog catalog/clip_catalog.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.eval.clip_profiles import load_profiles
from src.eval.rule_eval import WEIGHTS, spearman
from src.eval.rule_eval_lite import LiteEvaluator

KEYS = ("total", *WEIGHTS)


def _value(score: dict, key: str) -> float:
    return float(score["total"] if key == "total" else score["metrics"][key])


def agreement(pairs: list[tuple[dict, dict]]) -> dict:
    """(本物, 軽量版) の score の組から、一致の度合いを計算する。"""
    out: dict = {"n": len(pairs)}
    for key in KEYS:
        real = np.array([_value(r, key) for r, _ in pairs])
        lite = np.array([_value(e, key) for _, e in pairs])
        varies = len(pairs) >= 3 and real.std() > 1e-9 and lite.std() > 1e-9
        out[key] = {
            "pearson": round(float(np.corrcoef(real, lite)[0, 1]), 3) if varies else None,
            "spearman": round(spearman(real, lite), 3) if varies else None,
            "mean_diff": round(float((lite - real).mean()), 3),
            "mae": round(float(np.abs(lite - real).mean()), 3),
        }
    out["pass_agree"] = round(float(np.mean([r["pass"] == e["pass"] for r, e in pairs])), 3)
    return out


def collect(data_dir: Path, catalog: dict, profiles: dict | None = None) -> list[tuple[dict, dict]]:
    """data_dir の下の、score.json と cue.json のそろった実行を軽量版でも採点する。"""
    pairs = []
    for curves_path in sorted(data_dir.glob("*/curves.json")):
        curves = json.loads(curves_path.read_text(encoding="utf-8"))
        lite = LiteEvaluator(curves, catalog, profiles)
        for score_path in sorted(curves_path.parent.glob("*/score.json")):
            cue_path = score_path.parent / "cue.json"
            if not cue_path.exists():
                continue
            real = json.loads(score_path.read_text(encoding="utf-8"))
            envelope = json.loads(cue_path.read_text(encoding="utf-8"))
            pairs.append((real, lite(envelope)))
    return pairs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="軽量版ルール評価と本物を比べる")
    parser.add_argument("data_dir", type=Path, help="data/ (曲ごとのフォルダが並ぶ場所)")
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    args = parser.parse_args(argv)
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    pairs = collect(args.data_dir, catalog, load_profiles())
    if not pairs:
        raise SystemExit(f"{args.data_dir} に score.json のある実行がない")
    print(json.dumps(agreement(pairs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
