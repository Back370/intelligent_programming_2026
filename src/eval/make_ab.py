"""1 か所だけが違う映像を、A / B と伏せて作る (HUM-01 の試し)。

ルールベース方策の案をもとに、drop だけを変えた 2 本を作る。ほかは同じ。

--test speed (drop の速さ)
- normal: ルールベース方策が選んだ速さのまま
- slow: drop の cue をすべて 0.5 倍にする

--test cuts (drop で素材を替える間隔)
- hold: ルールベース方策のまま (同じ素材が約 8 小節続く)
- cuts: 2 小節ごとに、小節の頭で別の素材に替える。速さと効果プリセットは変えない

曲ごとに energy が最も高い drop を選び、その 2 小節前から 10 小節を切り出す。
どちらが A かは曲ごとに乱数で決め、答えは answer_key.json に書く (投票が終わるまで見ない)。

使い方:
    python -m src.eval.make_ab 曲1.mp3 曲2.mp3 [--test cuts] [--out data/ab_test]
    → <out>/1_A.mp4, 1_B.mp4, …、votes.csv、answer_key.json
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import shutil
import subprocess
from pathlib import Path

from src.extract.extract_params import extract
from src.policy.actions import FLASH_LIMIT_PER_SEC, clip_flash_rate
from src.policy.baselines import CATEGORY_BONUS, PREFERRED_CATEGORIES
from src.policy.plan import write_cue
from src.policy.validate_cue import validate_cue_document
from src.render.clips import DATASET_DIR
from src.render.render import FPS, Timing, render

CATALOG = Path("catalog/clip_catalog.json")
SLOW_SPEED = 0.5
CUT_BARS = 2
LEAD_BARS = 2
CLIP_BARS = 10


def pick_drop(sections: list[dict]) -> dict | None:
    """energy が最も高い drop。同じなら先に出てくるほう。drop がなければ None。"""
    drops = [s for s in sections if s["label"] == "drop"]
    return max(drops, key=lambda s: s["energy"]) if drops else None


def slow_drops(envelope: dict, speed: float = SLOW_SPEED) -> dict:
    """drop の cue の速さだけを speed に替えた案。もとの案は変えない。"""
    out = copy.deepcopy(envelope)
    for sec in out["cue_sheet"]["sections"]:
        if sec["label"] == "drop":
            for cue in sec["cues"]:
                cue["speed"] = speed
    return out


def usable(candidates: list[str], clips: dict[str, dict], energy: float, speed: float) -> list[str]:
    """区間の候補を、ルールベース方策と同じ考え方 (動きの近さ + カテゴリ) で合う順に並べる。
    その速さで点滅の上限を超える素材は除く。"""

    def mismatch(i: str) -> float:
        bonus = CATEGORY_BONUS if clips[i]["category"] in PREFERRED_CATEGORIES["drop"] else 0.0
        return abs(clips[i]["motion"] - energy) - bonus

    ok = [i for i in candidates if clip_flash_rate(clips[i], speed) <= FLASH_LIMIT_PER_SEC]
    return sorted(ok, key=lambda i: (mismatch(i), i))


def cut_drops(envelope: dict, clips: dict[str, dict], energies: dict[str, float]) -> dict:
    """drop の素材を、区間の候補の中で CUT_BARS 小節ごとに替えた案。最初の素材はもとと同じ。"""
    out = copy.deepcopy(envelope)
    sections = out["cue_sheet"]["sections"]
    for k, sec in enumerate(sections):
        if sec["label"] != "drop":
            continue
        first, last = sec["bars"]
        starts = list(range(first, last + 1, CUT_BARS))
        if len(starts) > 1 and last + 1 - starts[-1] < CUT_BARS:
            starts.pop()  # 端数の小節は前の素材に含める
        old = sec["cues"]
        speed = max(c["speed"] for c in old)
        pool = usable(sec["candidates"], clips, energies[sec["id"]], speed)
        opening = old[0]["clip"]
        order = [opening, *[c for c in pool if c != opening]]
        following = sections[k + 1]["cues"][0]["clip"] if k + 1 < len(sections) else None
        cues = []
        for i, bar in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else last + 1
            parent = [c for c in old if c["bar"] <= bar][-1]
            clip = order[i % len(order)]
            if end == last + 1 and clip == following:
                clip = next(c for c in order if c not in (clip, cues[-1]["clip"] if cues else None))
            cue = {**copy.deepcopy(parent), "bar": bar, "n_bars": end - bar, "clip": clip}
            if i > 0:
                cue["transition"] = {"type": "cut", "beats": 0}
            cues.append(cue)
        sec["cues"] = cues
        if k + 1 < len(sections) and cues[-1]["clip"] != following:
            after = sections[k + 1]["cues"][0]
            if after["transition"]["type"] == "none":
                after["transition"] = {"type": "cut", "beats": 0}
    return out


def trim(envelope: dict, curves: dict, first_bar: int, n_bars: int) -> tuple[dict, dict, float]:
    """first_bar から n_bars 小節だけの案と curves、曲の中での始まりの時刻 (秒)。"""
    g = envelope["cue_sheet"]["global"]
    timing = Timing(curves["n_frames"], g["bpm"], g["bar_sec"], curves["bar_offset_sec"])
    last_bar = min(g["n_bars"], first_bar + n_bars)
    f0, f1 = timing.bar_frame(first_bar), timing.bar_frame(last_bar)

    out = copy.deepcopy(envelope)
    sections = []
    for sec in out["cue_sheet"]["sections"]:
        cues = []
        for cue in sec["cues"]:
            a, b = max(cue["bar"], first_bar), min(cue["bar"] + cue["n_bars"], last_bar)
            if a < b:
                cues.append({**cue, "bar": a - first_bar, "n_bars": b - a})
        if cues:
            bars = [cues[0]["bar"], cues[-1]["bar"] + cues[-1]["n_bars"] - 1]
            sections.append({**sec, "bars": bars, "cues": cues})
    sections[0]["cues"][0]["transition"] = {"type": "none", "beats": 0}
    out["cue_sheet"]["sections"] = sections
    out["cue_sheet"]["global"]["n_bars"] = last_bar - first_bar

    n = curves["n_frames"]
    short = {k: v[f0:f1] if isinstance(v, list) and len(v) == n else v for k, v in curves.items()}
    short.update(n_frames=f1 - f0, duration_sec=round((f1 - f0) / FPS, 3), bar_offset_sec=0.0)
    return out, short, f0 / FPS


def make_clip(
    envelope: dict, curves: dict, audio: Path, start: float, work: Path, out: Path, dataset: Path
) -> None:
    """1 案ぶんの映像を作り、曲の start 秒からの音をつけて out に書く。"""
    work.mkdir(parents=True, exist_ok=True)
    cue_path, curves_path = work / "cue.json", work / "curves.json"
    cue_path.write_text(json.dumps(envelope, ensure_ascii=False), encoding="utf-8")
    curves_path.write_text(json.dumps(curves), encoding="utf-8")
    render(
        cue_path,
        curves_path,
        work,
        catalog_path=CATALOG,
        dataset_dir=dataset,
        width=640,
        height=480,
        quality=90,
    )
    command = ["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS)]
    command += ["-i", str(work / "frames" / "%06d.jpg"), "-ss", f"{start:.3f}", "-i", str(audio)]
    command += ["-map", "0:v", "-map", "1:a", "-t", f"{curves['n_frames'] / FPS:.3f}"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac"]
    command += ["-map_metadata", "-1", "-movflags", "+faststart", str(out)]
    subprocess.run(command, check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="1 か所だけが違う映像を A / B と伏せて作る")
    parser.add_argument("songs", type=Path, nargs="+")
    parser.add_argument("--test", choices=("speed", "cuts"), default="speed")
    parser.add_argument("--out", type=Path, default=Path("data/ab_test"))
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    if (args.out / "answer_key.json").exists():
        parser.error(f"{args.out} には前の結果がある。--out で別のフォルダを指定する")
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    clips = {c["id"]: c for c in (catalog["clips"] if isinstance(catalog, dict) else catalog)}
    rng = random.Random(args.seed)
    key, votes = [], []
    for song in args.songs:
        no = len(key) + 1
        work = args.out / "work" / str(no)
        brief_path, curves_path = extract(song, work / "song")
        brief = json.loads(brief_path.read_text(encoding="utf-8"))
        curves = json.loads(curves_path.read_text(encoding="utf-8"))
        drop = pick_drop(brief["sections"])
        if drop is None:
            print(f"{song.name}: drop がないので飛ばす")
            continue
        cue_path = write_cue(
            brief_path, CATALOG, work / "20261223-000000-ab00", "rule", curves_path=curves_path
        )
        rule = json.loads(cue_path.read_text(encoding="utf-8"))
        if args.test == "speed":
            plans = [("normal", rule), ("slow", slow_drops(rule))]
        else:
            energies = {s["id"]: s["energy"] for s in brief["sections"]}
            plans = [("hold", rule), ("cuts", cut_drops(rule, clips, energies))]
        for name, envelope in plans:
            errors = validate_cue_document(envelope, catalog=catalog, brief=brief)
            if errors:
                raise ValueError(f"{song.name} の {name} が検査を通らない:\n" + "\n".join(errors))

        first_bar = max(0, drop["bars"][0] - LEAD_BARS)
        rng.shuffle(plans)
        answer = {"no": no, "song": song.name, "test": args.test}
        for side, (name, envelope) in zip("AB", plans, strict=True):
            sheet, short, start = trim(envelope, curves, first_bar, CLIP_BARS)
            out = args.out / f"{no}_{side}.mp4"
            make_clip(sheet, short, song, start, work / name, out, args.dataset_dir)
            answer[side] = name
            answer["start_sec"] = round(start, 2)
        key.append(answer)
        votes.append({"no": no, "song": song.name, "better": "", "why": ""})
        shutil.rmtree(work)
        print(f"{no}: {song.name} できた", flush=True)

    if not key:
        return
    with (args.out / "votes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(votes[0]))
        w.writeheader()
        w.writerows(votes)
    (args.out / "answer_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"書いた: {args.out} (answer_key.json は投票が終わるまで開かない)")


if __name__ == "__main__":
    main()
