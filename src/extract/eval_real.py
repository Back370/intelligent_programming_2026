"""① パラメータ抽出の精度を、耳で付けた答えのある実曲で測る。

答えのファイル (CSV, UTF-8) は 1 行に 1 区間の頭を書く:

    song,bpm,start_sec,label
    atlasaudio-edm-606245.mp3,,0,intro
    atlasaudio-edm-606245.mp3,,15.0,build
    atlasaudio-edm-606245.mp3,,30.5,drop

- song: dataset/songs/ の中のファイル名
- bpm: わかれば書く (空でもよい)
- start_sec: 区間の頭の時刻 (秒)。各曲の最初の行は 0
- label: intro / verse / chorus / build / drop / break / outro
  (chorus はポップのサビ。抽出は chorus を出さないので、何と判定されたかを見る)

測るもの (1 曲ごと):
- bpm_err: 推定 BPM と答えの差。倍・半分 (例 64 と 128) のずれも別に見る
- boundary_f: 区間の変わり目の当たり具合 (F 値)。答えから ±BOUNDARY_TOL_SEC 秒以内なら当たり
- label_acc: 0.5 秒ごとにラベルが答えと同じ割合 (chorus は除く)
- chorus_as: 答えの chorus の時間に、抽出が付けたラベルの内訳

使い方:
    python -m src.extract.eval_real dataset/songs/truth.csv [--songs-dir dataset/songs]
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.extract.extract_params import SR, analyze, song_id_of

BOUNDARY_TOL_SEC = 2.0
STEP_SEC = 0.5


def read_truth(path: Path) -> dict[str, dict]:
    """曲ごとに {bpm, sections: [(start_sec, label), ...]} を返す。"""
    songs: dict[str, dict] = defaultdict(lambda: {"bpm": None, "sections": []})
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["song"].strip()
            if not name:
                continue
            if row.get("bpm", "").strip():
                songs[name]["bpm"] = float(row["bpm"])
            songs[name]["sections"].append((float(row["start_sec"]), row["label"].strip().lower()))
    for s in songs.values():
        s["sections"].sort()
    return dict(songs)


def boundary_f(truth: list[float], found: list[float], tol: float = BOUNDARY_TOL_SEC) -> float:
    """答えと見つけた変わり目 (秒) を 1 対 1 で対応させた F 値。"""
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


def label_at(sections: list[tuple[float, str]], t: float) -> str:
    """sections = [(start_sec, label), ...] の中で、時刻 t のラベル。"""
    label = sections[0][1]
    for start, lab in sections:
        if start <= t:
            label = lab
    return label


def bpm_errors(found: float, truth: float) -> tuple[float, float]:
    """(そのままの差, 倍・半分も許した差)。"""
    direct = abs(found - truth)
    octave = min(abs(found * k - truth) for k in (0.5, 1.0, 2.0))
    return direct, octave


def evaluate_song(path: Path, truth: dict) -> dict:
    import librosa

    y, _ = librosa.load(path, sr=SR, mono=True)
    brief, _ = analyze(y, song_id_of(path))
    duration = brief["duration_sec"]

    found = [(s["start_sec"], s["label"]) for s in brief["sections"]]
    true = truth["sections"]

    times = np.arange(0, duration, STEP_SEC)
    pairs = [(label_at(true, t), label_at(found, t)) for t in times]
    scored = [(t, f) for t, f in pairs if t != "chorus"]
    label_acc = sum(t == f for t, f in scored) / len(scored) if scored else float("nan")
    chorus_as = Counter(f for t, f in pairs if t == "chorus")

    true_b = [s for s, _ in true[1:]]
    found_b = [s for s, _ in found[1:]]

    row = {
        "song": path.name,
        "bpm_truth": truth["bpm"],
        "bpm_found": brief["bpm"],
        "bpm_err": None,
        "bpm_err_octave": None,
        "boundary_f": round(boundary_f(true_b, found_b), 3),
        "label_acc": round(label_acc, 3),
        "chorus_as": " ".join(f"{k}:{v * STEP_SEC:.0f}s" for k, v in chorus_as.most_common()),
        "truth": " ".join(f"{lab}@{s:g}" for s, lab in true),
        "found": " ".join(f"{lab}@{s:g}" for s, lab in found),
    }
    if truth["bpm"]:
        direct, octave = bpm_errors(brief["bpm"], truth["bpm"])
        row["bpm_err"], row["bpm_err_octave"] = round(direct, 2), round(octave, 2)
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="耳で付けた答えのある実曲で抽出の精度を測る")
    parser.add_argument("truth", type=Path)
    parser.add_argument("--songs-dir", type=Path, default=Path("dataset/songs"))
    parser.add_argument("--out", type=Path, default=Path("data/eval_real.csv"))
    args = parser.parse_args(argv)

    truth = read_truth(args.truth)
    rows = []
    for name, t in truth.items():
        path = args.songs_dir / name
        if not path.exists():
            print(f"見つからない: {path}")
            continue
        row = evaluate_song(path, t)
        rows.append(row)
        print(f"\n== {name} ==")
        print(f"  BPM: 答え {row['bpm_truth']} / 抽出 {row['bpm_found']}")
        print(f"  変わり目 F 値: {row['boundary_f']:.2f}   ラベル正解率: {row['label_acc']:.2f}")
        if row["chorus_as"]:
            print(f"  サビ (chorus) の判定: {row['chorus_as']}")
        print(f"  答え: {row['truth']}")
        print(f"  抽出: {row['found']}")

    if not rows:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n== まとめ ==")
    print(f"曲数: {len(rows)}")
    print(f"変わり目 F 値 (平均): {np.mean([r['boundary_f'] for r in rows]):.2f}")
    print(f"ラベル正解率 (平均): {np.nanmean([r['label_acc'] for r in rows]):.2f}")
    print(f"書いた: {args.out}")


if __name__ == "__main__":
    main()
