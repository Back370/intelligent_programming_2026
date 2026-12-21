"""① パラメータ抽出の精度を、答えのわかる合成曲で測る。

synth_song.py で BPM・曲の頭のずれ・構成を変えた合成曲を作り、
extract_params.analyze() の結果を答えと比べる。耳で聞く必要はない。

測るもの (1 曲ごと):
- bpm_err: 推定 BPM と正しい BPM の差
- bar_ok: 小節の頭 (bar_offset_sec) が正しい位置から 0.05 秒以内か
- boundary_f: 区間の変わり目の当たり具合 (F 値, 0〜1)。答えから ±1 小節以内なら当たり
- label_acc: 小節ごとのラベルが答えと同じ割合 (0〜1)

使い方:
    python -m src.extract.eval_synth [--out data/eval_synth.csv]
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from src.extract.extract_params import analyze
from src.extract.synth_song import DEFAULT_LAYOUT, make_song

BPMS = (90.0, 110.0, 128.0, 150.0, 174.0)
FIRST_DOWNBEATS = (0.0, 0.25, 0.8)
LAYOUTS = {
    "edm": DEFAULT_LAYOUT,
    "no_break": (("intro", 8), ("build", 8), ("drop", 16), ("build", 8), ("drop", 16), ("outro", 8)),
    "verse": (("intro", 8), ("verse", 16), ("build", 8), ("drop", 16), ("verse", 8), ("outro", 8)),
    "short": (("intro", 4), ("build", 4), ("drop", 8), ("break", 4), ("drop", 8), ("outro", 4)),
}
BOUNDARY_TOL_BARS = 1
BAR_OK_SEC = 0.05


def true_bar_labels(layout) -> list[str]:
    return [label for label, n in layout for _ in range(n)]


def true_boundaries(layout) -> list[int]:
    """区間の変わり目の小節番号 (0 番は含めない)。"""
    out, bar = [], 0
    for _, n in layout[:-1]:
        bar += n
        out.append(bar)
    return out


def boundary_f(truth: list[int], found: list[int], tol: int = BOUNDARY_TOL_BARS) -> float:
    """答えと見つけた変わり目を 1 対 1 で対応させた F 値。"""
    if not truth and not found:
        return 1.0
    used, hits = set(), 0
    for t in truth:
        for j, f in enumerate(found):
            if j not in used and abs(f - t) <= tol:
                used.add(j)
                hits += 1
                break
    if hits == 0:
        return 0.0
    p, r = hits / len(found), hits / len(truth)
    return 2 * p * r / (p + r)


def evaluate_one(bpm: float, first_downbeat: float, layout_name: str, seed: int = 0) -> dict:
    layout = LAYOUTS[layout_name]
    song = make_song(bpm, layout=layout, first_downbeat_sec=first_downbeat, seed=seed)
    brief, curves = analyze(song.y, song_id="synth")

    truth_labels = true_bar_labels(layout)
    found_labels = []
    for s in brief["sections"]:
        a, b = s["bars"]
        found_labels += [s["label"]] * (b - a + 1)
    n = min(len(truth_labels), len(found_labels))
    label_acc = sum(t == f for t, f in zip(truth_labels[:n], found_labels[:n])) / len(truth_labels)

    found_bounds = [s["bars"][0] for s in brief["sections"][1:]]
    true_offset = first_downbeat % song.bar_sec
    off_err = abs(curves["bar_offset_sec"] - true_offset)
    off_err = min(off_err, song.bar_sec - off_err)

    return {
        "layout": layout_name,
        "bpm": bpm,
        "first_downbeat": first_downbeat,
        "seed": seed,
        "bpm_found": brief["bpm"],
        "bpm_err": round(abs(brief["bpm"] - bpm), 2),
        "bar_ok": off_err <= BAR_OK_SEC,
        "boundary_f": round(boundary_f(true_boundaries(layout), found_bounds), 3),
        "label_acc": round(label_acc, 3),
        "truth": " ".join(f"{label}{n}" for label, n in layout),
        "found": " ".join(f"{s['label']}{s['bars'][1] - s['bars'][0] + 1}" for s in brief["sections"]),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="合成曲で抽出の精度を測る")
    parser.add_argument("--out", type=Path, default=Path("data/eval_synth.csv"))
    args = parser.parse_args(argv)

    rows = []
    cases = list(itertools.product(LAYOUTS, BPMS, FIRST_DOWNBEATS))
    for i, (layout_name, bpm, fd) in enumerate(cases, 1):
        row = evaluate_one(bpm, fd, layout_name)
        rows.append(row)
        print(
            f"[{i}/{len(cases)}] {layout_name:8s} bpm={bpm:5.1f} fd={fd:.2f} "
            f"bpm_err={row['bpm_err']:.2f} bar_ok={row['bar_ok']} "
            f"boundary_f={row['boundary_f']:.2f} label_acc={row['label_acc']:.2f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n== まとめ ==")
    print(f"曲数: {len(rows)}")
    print(f"BPM が 1 以内: {np.mean([r['bpm_err'] <= 1 for r in rows]):.0%}")
    print(f"小節の頭が正しい: {np.mean([r['bar_ok'] for r in rows]):.0%}")
    print(f"変わり目 F 値 (平均): {np.mean([r['boundary_f'] for r in rows]):.2f}")
    print(f"ラベル正解率 (平均): {np.mean([r['label_acc'] for r in rows]):.2f}")
    for name in LAYOUTS:
        sub = [r for r in rows if r["layout"] == name]
        print(
            f"  {name:8s} 変わり目 {np.mean([r['boundary_f'] for r in sub]):.2f} "
            f"/ ラベル {np.mean([r['label_acc'] for r in sub]):.2f}"
        )
    print(f"\n書いた: {args.out}")


if __name__ == "__main__":
    main()
