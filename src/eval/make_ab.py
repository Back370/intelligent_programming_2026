"""drop を速く流す案と遅く流す案の映像を、A / B と伏せて作る (HUM-01 の試し)。

ルールベース方策の案をもとに、drop の速さだけを変えた 2 本を作る。ほかは同じ。

- normal: ルールベース方策が選んだ速さのまま
- slow: drop の cue をすべて 0.5 倍にする

曲ごとに energy が最も高い drop を選び、その 4 秒前から 20 秒を切り出す。
どちらが A かは曲ごとに乱数で決め、答えは answer_key.json に書く (投票が終わるまで見ない)。

使い方:
    python -m src.eval.make_ab 曲1.mp3 曲2.mp3 [--out data/ab_test]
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
from src.policy.plan import write_cue
from src.render.clips import DATASET_DIR
from src.render.render import FPS, render

CATALOG = Path("catalog/clip_catalog.json")
SLOW_SPEED = 0.5
LEAD_SEC = 4.0
CLIP_SEC = 20.0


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


def drop_speeds(envelope: dict, section_id: str) -> list[float]:
    for sec in envelope["cue_sheet"]["sections"]:
        if sec["id"] == section_id:
            return [cue["speed"] for cue in sec["cues"]]
    return []


def cut_curves(curves: dict, end_sec: float) -> dict:
    """end_sec より後を捨てた curves。使わない部分のフレームを作らずに済む。"""
    n = min(curves["n_frames"], int(end_sec * FPS) + 1)
    out = {
        k: v[:n] if isinstance(v, list) and len(v) == curves["n_frames"] else v
        for k, v in curves.items()
    }
    return {**out, "n_frames": n, "duration_sec": round(n / FPS, 3)}


def make_clip(
    envelope: dict, curves: dict, audio: Path, start: float, work: Path, out: Path, dataset: Path
) -> None:
    """1 案ぶんの映像を作り、start 秒から CLIP_SEC 秒だけを曲の音つきで out に書く。"""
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
    first = int(round(start * FPS))
    command = ["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-start_number", str(first)]
    command += ["-i", str(work / "frames" / "%06d.jpg"), "-ss", f"{first / FPS:.3f}"]
    command += ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-t", str(CLIP_SEC)]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac"]
    command += ["-map_metadata", "-1", "-movflags", "+faststart", str(out)]
    subprocess.run(command, check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="drop の速さだけが違う映像を A / B と伏せて作る")
    parser.add_argument("songs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("data/ab_test"))
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    if (args.out / "answer_key.json").exists():
        parser.error(f"{args.out} には前の結果がある。--out で別のフォルダを指定する")
    args.out.mkdir(parents=True, exist_ok=True)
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
        run_dir = work / "20261223-000000-ab00"
        cue_path = write_cue(brief_path, CATALOG, run_dir, "rule", curves_path=curves_path)
        normal = json.loads(cue_path.read_text(encoding="utf-8"))
        speeds = drop_speeds(normal, drop["id"])
        if all(s <= SLOW_SPEED for s in speeds):
            print(f"{song.name}: もとの案の drop がすでに遅いので飛ばす")
            continue
        start = max(0.0, drop["start_sec"] - LEAD_SEC)
        short = cut_curves(curves, start + CLIP_SEC)
        plans = [("normal", normal), ("slow", slow_drops(normal))]
        rng.shuffle(plans)
        answer = {
            "no": no,
            "song": song.name,
            "start_sec": round(start, 2),
            "normal_speeds": speeds,
        }
        for side, (name, envelope) in zip("AB", plans, strict=True):
            out = args.out / f"{no}_{side}.mp4"
            make_clip(envelope, short, song, start, work / name, out, args.dataset_dir)
            answer[side] = name
        key.append(answer)
        votes.append({"no": no, "alia": "", "endo": "", "kuwana": ""})
        shutil.rmtree(work)
        print(f"{no}: {song.name} できた")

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
