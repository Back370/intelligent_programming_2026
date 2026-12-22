"""人の目での比較評価 (HUM-01・JDG-02) を PC の画面でやるための準備と集計。

M5GO を待たずに進めるため (2026-12-23 決定)、同じ曲の 2 案を左右に並べた 1 本の動画 (曲の音つき) を
作り、ブラウザで見て「どちらが曲に合っているか」を選んでもらう。左右の映像と音は 1 本の動画なので
ずれない。どの方式の案かは見せず、組の順番と左右は評価する人ごとにランダムにする (testing.md §5)。

- 長さ: 曲ごとに同じ範囲 (既定 40 秒) を切り出す。最初の drop の少し前から始め、
  盛り上がりに入るところを見せる。drop がない曲は energy の最も高い区間の頭
- 案: data/<song_id>/<run_id>/cue.json の policy (version と checkpoint) で選ぶ。
  同じ方策の実行が複数あれば run_id の順で最初のもの
- 結果: results/human_eval.csv に 1 回答 1 行 (server.py が書く)

使い方:
    python -m src.human.review prepare <session> --songs <song_id ...> \\
        --policies rule-v2 random-v1 split17-s0@400k
    python -m src.human.server data/human/<session>/        # ブラウザで評価する
    python -m src.human.review summary data/human/<session>/ [--csv results/human_eval.csv]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from src.pipeline import make_song_id
from src.render.render import FPS
from src.render.render import render as render_frames

DATA_DIR = Path("data")
MUSIC_DIR = Path("dataset/music")
CSV_PATH = Path("results/human_eval.csv")
WINDOW_SEC = 40.0
LEAD_SEC = 10.0
"""切り出す範囲を、最初の drop の頭のこれだけ前から始める。"""
GAP_PX = 8
"""左右の映像の間の黒い隙間の幅。"""
METRICS = ("sync", "arc", "variety", "calm")

CSV_FIELDS = [
    "answered_at",
    "rater",
    "session",
    "pair_id",
    "song_id",
    "left_run",
    "right_run",
    "left_policy",
    "right_policy",
    "choice",
    "winner_policy",
    "comment",
    "watched_sec",
]


def policy_key(envelope: dict) -> str:
    """cue.json の policy を「version」か「version@checkpoint」の文字列にする。"""
    p = envelope.get("policy", {})
    key = str(p.get("version", "?"))
    return f"{key}@{p['checkpoint']}" if p.get("checkpoint") else key


def choose_window(brief: dict, window_sec: float = WINDOW_SEC, lead_sec: float = LEAD_SEC):
    """切り出す範囲 (開始秒, 長さ秒)。最初の drop の頭の lead_sec 前から window_sec。"""
    sections = brief["sections"]
    drops = [s for s in sections if s["label"] == "drop"]
    target = drops[0] if drops else max(sections, key=lambda s: s["energy"])
    duration = brief["duration_sec"]
    length = min(window_sec, duration)
    start = min(max(0.0, target["start_sec"] - lead_sec), duration - length)
    return round(start, 3), round(length, 3)


def find_runs(song_dir: Path, policies: list[str]) -> dict[str, Path]:
    """方策ごとに、cue.json と score.json のある実行のフォルダを 1 つ選ぶ。"""
    found: dict[str, Path] = {}
    for cue in sorted(song_dir.glob("*/cue.json")):
        key = policy_key(json.loads(cue.read_text(encoding="utf-8")))
        if key in policies and key not in found and (cue.parent / "score.json").exists():
            found[key] = cue.parent
    missing = [p for p in policies if p not in found]
    if missing:
        raise FileNotFoundError(f"{song_dir} に {missing} の実行 (cue.json と score.json) がない")
    return {p: found[p] for p in policies}


def find_audio(song_ids: list[str], music_dir: Path = MUSIC_DIR) -> dict[str, Path]:
    """song_id → 曲の音声ファイル (SHA-1 で照らし合わせる)。"""
    out = {}
    for path in sorted(music_dir.iterdir()):
        if path.suffix.lower() in {".mp3", ".wav", ".flac", ".m4a", ".ogg"}:
            sid = make_song_id(path)
            if sid in song_ids:
                out[sid] = path
    missing = [s for s in song_ids if s not in out]
    if missing:
        raise FileNotFoundError(f"{music_dir} に曲 {missing} の音声がない")
    return out


def _seed(*parts: str) -> int:
    return int(hashlib.sha1("/".join(parts).encode()).hexdigest()[:8], 16)


def order_for(rater: str, pair_ids: list[str]) -> list[str]:
    """評価する人ごとの組の順番 (名前から決まるので、途中でやめても同じ順で続く)。"""
    ids = sorted(pair_ids)
    random.Random(_seed("order", rater)).shuffle(ids)
    return ids


def flipped_for(rater: str, pair_id: str) -> bool:
    """この人にこの組を見せるとき、b を左にするか。"""
    return _seed("side", rater, pair_id) % 2 == 1


def make_pairs(song_id: str, runs: dict[str, Path], start: float, length: float) -> list[dict]:
    """方策の組み合わせごとの組 (a と b は policies の順)。"""
    pairs = []
    for (pa, ra), (pb, rb) in combinations(runs.items(), 2):
        sides = {}
        for side, policy, run in (("a", pa, ra), ("b", pb, rb)):
            score = json.loads((run / "score.json").read_text(encoding="utf-8"))
            sides[side] = {
                "policy": policy,
                "run_id": run.name,
                "total": score["total"],
                "metrics": {m: score["metrics"][m] for m in METRICS},
            }
        pid = f"{song_id}-{len(pairs)}"
        pairs.append(
            {
                "id": pid,
                "song_id": song_id,
                "start_sec": start,
                "length_sec": length,
                **sides,
                "video_ab": f"videos/{pid}-ab.mp4",
                "video_ba": f"videos/{pid}-ba.mp4",
            }
        )
    return pairs


def encode_pair(
    left_frames: Path, right_frames: Path, audio: Path, start: float, length: float, out: Path
) -> Path:
    """左右 2 つの JPEG の並びと曲の音声から、範囲を切り出した 1 本の動画を作る。"""
    first = int(round(start * FPS))
    n = int(round(length * FPS))
    video_in = [
        "-start_number",
        str(first),
        "-framerate",
        str(FPS),
    ]
    command = [
        "ffmpeg", "-v", "error", "-y",
        *video_in, "-i", str(left_frames / "%06d.jpg"),
        *video_in, "-i", str(right_frames / "%06d.jpg"),
        "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(audio),
        "-filter_complex",
        f"[0:v]pad=iw+{GAP_PX}:ih:0:0:black[l];[l][1:v]hstack=inputs=2[v]",
        "-map", "[v]", "-map", "2:a",
        "-frames:v", str(n),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        "-c:a", "aac", "-shortest",
        str(out),
    ]  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True, capture_output=True, text=True)
    return out


def prepare(
    session: str,
    song_ids: list[str],
    policies: list[str],
    data_dir: Path = DATA_DIR,
    music_dir: Path = MUSIC_DIR,
    catalog_path: Path = Path("catalog/clip_catalog.json"),
    window_sec: float = WINDOW_SEC,
) -> Path:
    """data/human/<session>/ に、組ごとの動画 (左右を入れ替えた 2 本) と manifest.json を作る。"""
    out = data_dir / "human" / session
    audio = find_audio(song_ids, music_dir)
    pairs = []
    for song_id in song_ids:
        song_dir = data_dir / song_id
        brief = json.loads((song_dir / "brief.json").read_text(encoding="utf-8"))
        start, length = choose_window(brief, window_sec)
        runs = find_runs(song_dir, policies)
        frames = {}
        for policy, run in runs.items():
            render_dir = out / "renders" / run.name
            if not (render_dir / "frames.json").exists():
                render_frames(
                    run / "cue.json",
                    song_dir / "curves.json",
                    render_dir,
                    catalog_path=catalog_path,
                )
            frames[policy] = render_dir / "frames"
        for pair in make_pairs(song_id, runs, start, length):
            fa, fb = frames[pair["a"]["policy"]], frames[pair["b"]["policy"]]
            encode_pair(fa, fb, audio[song_id], start, length, out / pair["video_ab"])
            encode_pair(fb, fa, audio[song_id], start, length, out / pair["video_ba"])
            pairs.append(pair)
            print(f"{pair['id']}: {pair['a']['policy']} / {pair['b']['policy']}", flush=True)
    shutil.rmtree(out / "renders", ignore_errors=True)
    manifest = {
        "session": session,
        "policies": policies,
        "window_sec": window_sec,
        "pairs": pairs,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return out


# ── 集計 ─────────────────────────────────────────────


def read_answers(csv_path: Path, session: str) -> list[dict]:
    """この session の回答。同じ人が同じ組に何度も答えたら最後の 1 つ。"""
    if not csv_path.exists():
        return []
    latest = {}
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["session"] == session:
                latest[(row["rater"], row["pair_id"])] = row
    return list(latest.values())


def outcome(row: dict, pair: dict) -> float:
    """a から見た結果。a の勝ち 1、引き分け 0.5、負け 0。"""
    if row["choice"] == "tie":
        return 0.5
    winner = row["left_run"] if row["choice"] == "left" else row["right_run"]
    return 1.0 if winner == pair["a"]["run_id"] else 0.0


def summarize(manifest: dict, answers: list[dict]) -> dict:
    """方策ごとの勝率、人どうしの一致率、ルール評価 (曲全体の score.json) との一致。"""
    pairs = {p["id"]: p for p in manifest["pairs"]}
    by_pair: dict[str, list[float]] = defaultdict(list)
    wins: Counter = Counter()
    games: Counter = Counter()
    raters = sorted({r["rater"] for r in answers})
    for row in answers:
        pair = pairs.get(row["pair_id"])
        if pair is None:
            continue
        y = outcome(row, pair)
        by_pair[pair["id"]].append(y)
        for side, score in (("a", y), ("b", 1 - y)):
            wins[pair[side]["policy"]] += score
            games[pair[side]["policy"]] += 1

    agree = total = 0
    for ys in by_pair.values():
        for y1, y2 in combinations(ys, 2):
            agree += y1 == y2
            total += 1

    # 人の多数決で勝ち負けが決まった組で、ルール評価の点の高い案が勝っているか
    rule_hits: Counter = Counter()
    decided = 0
    for pid, ys in by_pair.items():
        mean = sum(ys) / len(ys)
        if mean == 0.5:
            continue
        decided += 1
        pair = pairs[pid]
        human_a = mean > 0.5
        for key in ("total", *METRICS):
            va = pair["a"]["total"] if key == "total" else pair["a"]["metrics"][key]
            vb = pair["b"]["total"] if key == "total" else pair["b"]["metrics"][key]
            if va != vb and (va > vb) == human_a:
                rule_hits[key] += 1

    return {
        "session": manifest["session"],
        "raters": raters,
        "n_answers": len(answers),
        "n_pairs": len(pairs),
        "win_rate": {p: round(wins[p] / games[p], 3) for p in manifest["policies"] if games[p]},
        "games": {p: games[p] for p in manifest["policies"]},
        "rater_agreement": round(agree / total, 3) if total else None,
        "rater_agreement_n": total,
        "decided_pairs": decided,
        "rule_agreement": {
            k: round(rule_hits[k] / decided, 3) if decided else None for k in ("total", *METRICS)
        },
    }


def to_markdown(s: dict) -> str:
    lines = [
        f"# 人の比較評価の集計 ({s['session']})",
        "",
        f"- 評価した人: {', '.join(s['raters']) or 'なし'}",
        f"- 回答 {s['n_answers']} 件 / 組 {s['n_pairs']}",
        "",
        "| 方策 | 勝率 (引き分けは 0.5) | 比べた回数 |",
        "|---|---|---|",
    ]
    for p, rate in s["win_rate"].items():
        lines.append(f"| {p} | {rate:.3f} | {s['games'][p]} |")
    agree = s["rater_agreement"]
    lines += [
        "",
        f"- 人どうしの一致率: {agree if agree is not None else '—'} "
        f"(同じ組に答えた 2 人の組 {s['rater_agreement_n']} 件)",
        f"- 人の多数決で勝ち負けが決まった組: {s['decided_pairs']}",
        "- その組で、ルール評価 (曲全体) の高い案を人も選んだ割合: "
        + ", ".join(
            f"{k} {v:.3f}" if v is not None else f"{k} —" for k, v in s["rule_agreement"].items()
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="人の目での比較評価の準備と集計")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="組ごとの動画と manifest.json を作る")
    p.add_argument("session")
    p.add_argument("--songs", nargs="+", required=True)
    p.add_argument("--policies", nargs="+", required=True)
    p.add_argument("--window-sec", type=float, default=WINDOW_SEC)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    s = sub.add_parser("summary", help="回答を集計する")
    s.add_argument("session_dir", type=Path)
    s.add_argument("--csv", type=Path, default=CSV_PATH)
    s.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "prepare":
        out = prepare(
            args.session, args.songs, args.policies, args.data_dir, window_sec=args.window_sec
        )
        print(out)
    else:
        manifest = json.loads((args.session_dir / "manifest.json").read_text(encoding="utf-8"))
        md = to_markdown(summarize(manifest, read_answers(args.csv, manifest["session"])))
        if args.out:
            args.out.write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
