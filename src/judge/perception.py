"""審査役に映像が見えているかを確かめる (JDG-01)。docs/judge_check.md。

2 案を比べさせる聞き方 (probe.py) では、審査役は先に見せた案を選んでしまう。その原因が
「映像の違いが見えていない」のか「見えているが比べる段で順番に流される」のかを切り分ける。

約 WINDOW_SEC 秒の映像 1 本 (音なしの動画、probe.video_window) だけを渡し、比べさせずに
「動きの速さ」と「明るさ」を 1〜5 で答えさせる。同じ範囲のフレームから測った値
(オプティカルフローの大きさ・前のフレームとの差・平均の輝度。src/eval/visual.py) と比べる。

- 答えは {"motion": 1〜5, "brightness": 1〜5}。理由は書かせない (数字の確率を読むため)
- 数字の確率 (logprobs) で重みを付けた期待値も残す (logprobs.expected)
- 集計: 測った値との順位相関 (Spearman) と、測った値が CLEAR_RATIO 倍以上違う範囲どうしで、
  大きいほうに大きい数字を付けた割合

使い方:
    python -m src.judge.perception run <runs.json> <out.jsonl> --base-url <URL>/v1 --model <ID>
    python -m src.judge.perception summary <out.jsonl>

runs.json は [{"song_dir": "data/<song_id>", "run": "<run_id>"}]。
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from src.judge.client import text_part
from src.judge.logprobs import JsonProbClient, expected, value_probs
from src.judge.probe import video_part, video_window, windows

WINDOW_SEC = 10.0
CLEAR_RATIO = 2.0
"""測った値がこの倍率以上違う範囲の組を「人なら迷わない差」として数える。"""
LEVELS = ["1", "2", "3", "4", "5"]

SYSTEM_PROMPT = """\
あなたは映像を見て、その特徴を数字で答える係です。音のない短い映像を 1 本渡します。

- motion: 映像の動きの速さと大きさ。1 = ほとんど止まっている、2 = ゆっくり動く、3 = 中くらい、\
4 = 速く動く、5 = 非常に速く激しく動く (画面全体が素早く変わる)
- brightness: 画面全体の明るさ。1 = ほぼ真っ暗、2 = 暗い、3 = 中くらい、4 = 明るい、5 = とても明るい

答えは次の JSON だけを書いてください。
{"motion": 1〜5 の整数, "brightness": 1〜5 の整数}
"""

SCHEMA = {
    "type": "object",
    "required": ["motion", "brightness"],
    "additionalProperties": False,
    "properties": {
        "motion": {"enum": [1, 2, 3, 4, 5]},
        "brightness": {"enum": [1, 2, 3, 4, 5]},
    },
}

QUESTION = "この映像の motion と brightness を、決めた JSON の形で答えてください。"


def make_client(base_url: str, model: str) -> JsonProbClient:
    return JsonProbClient(base_url, model, SYSTEM_PROMPT, SCHEMA, max_tokens=32)


def measure(run_dir: Path, frames_doc: dict, start: float, end: float) -> dict:
    """start〜end 秒のフレームから測った、動き (flow・diff) と明るさ (luma) の平均。"""
    from src.eval.visual import decode_jpeg_for_analysis, flow_magnitude, frame_diff, luma

    fps = frames_doc["fps"]
    frames = frames_doc["frames"][int(round(start * fps)) : int(round(end * fps))]
    rgb = np.stack([decode_jpeg_for_analysis((run_dir / f["file"]).read_bytes()) for f in frames])
    lum = luma(rgb)
    return {
        "flow": float(flow_magnitude(lum)[1:].mean()),
        "diff": float(frame_diff(lum)[1:].mean()),
        "luma": float(lum.mean()),
    }


def ask_window(client: JsonProbClient, video: Path) -> dict:
    content = [text_part("映像 (音なし):"), video_part(video), text_part(QUESTION)]
    answer, response = client.ask_json(content)
    out = {"motion": answer["motion"], "brightness": answer["brightness"]}
    for key in ("motion", "brightness"):
        probs = value_probs(response, key, LEVELS)
        out[f"{key}_exp"] = None if probs is None else round(expected(probs), 3)
    return out


def run(runs: list[dict], out: Path, client: JsonProbClient, window: float = WINDOW_SEC) -> None:
    with out.open("a", encoding="utf-8") as f:
        for item in runs:
            song_dir = Path(item["song_dir"])
            run_dir = song_dir / item["run"]
            doc = json.loads((run_dir / "frames.json").read_text(encoding="utf-8"))
            brief = json.loads((song_dir / "brief.json").read_text(encoding="utf-8"))
            for start, end in windows(brief["duration_sec"], window):
                row = {**item, "start": round(start, 2), "end": round(end, 2)}
                row |= measure(run_dir, doc, start, end)
                row |= ask_window(client, video_window(run_dir, doc, start, end))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            print(item["song_dir"], item["run"], flush=True)


# ── 集計 ─────────────────────────────────────────────────


def _ranks(x: list[float]) -> np.ndarray:
    """順位 (同じ値は順位の平均)。"""
    v = np.asarray(x, dtype=float)
    ranks = np.empty(len(v))
    ranks[np.argsort(v, kind="stable")] = np.arange(len(v))
    for u in np.unique(v):
        ranks[v == u] = ranks[v == u].mean()
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    """順位相関。どちらかが全部同じ値なら nan。"""
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def clear_pair_accuracy(measured: list[float], answered: list[float]) -> tuple[float, int]:
    """測った値が CLEAR_RATIO 倍以上違う組で、大きいほうに大きい数字を付けた割合と組の数。

    答えが同じ数字のときは 0.5 と数える。
    """
    hits, n = 0.0, 0
    for i, j in itertools.combinations(range(len(measured)), 2):
        lo, hi = sorted((i, j), key=lambda k: measured[k])
        if measured[hi] < CLEAR_RATIO * max(measured[lo], 1e-9):
            continue
        n += 1
        if answered[hi] > answered[lo]:
            hits += 1
        elif answered[hi] == answered[lo]:
            hits += 0.5
    return (hits / n if n else float("nan")), n


def summarize(rows: list[dict]) -> dict:
    out: dict[str, dict] = {"windows": len(rows)}
    for key, measured in (("motion", "flow"), ("motion", "diff"), ("brightness", "luma")):
        m = [r[measured] for r in rows]
        for answered in (key, f"{key}_exp"):
            a = [r[answered] for r in rows if r[answered] is not None]
            if len(a) != len(m):
                continue
            acc, n = clear_pair_accuracy(m, a)
            out[f"{answered}~{measured}"] = {
                "spearman": round(spearman(m, a), 3),
                "clear_pairs": n,
                "clear_pair_accuracy": round(acc, 3),
            }
    out["motion_counts"] = {v: sum(r["motion"] == int(v) for r in rows) for v in LEVELS}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="審査役に映像が見えているかを確かめる")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--window", type=float, default=WINDOW_SEC)
    p.add_argument("--usage", type=Path, help="問い合わせごとのトークン数と時間を書く JSONL")
    p = sub.add_parser("summary")
    p.add_argument("out", type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "run":
        client = make_client(args.base_url, args.model)
        client.usage_log = [] if args.usage else None
        run(json.loads(args.runs.read_text(encoding="utf-8")), args.out, client, args.window)
        if args.usage:
            with args.usage.open("a", encoding="utf-8") as u:
                for row in client.usage_log:
                    u.write(json.dumps({"method": "perception", **row}) + "\n")
    rows = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()]
    json.dump(summarize(rows), sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
