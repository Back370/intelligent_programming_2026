"""④' LLM 審査役で、同じ曲の案を 2 つずつ比べる (JDG-01)。docs/architecture.md §5.1。

- 1 組 (案 a・案 b) につき、順番を入れ替えて 2 回聞く (a を A にして 1 回、b を A にして 1 回)。
  2 回の判定が割れたら引き分け (tie) にする。先に見せた案を選びやすい偏りを打ち消すため
- 答えが決めた形に合わなければ、MAX_RETRIES 回まで聞き直す
- 案ごとの点数は、同じ曲の他の案に対する勝率 (勝ち 1・引き分け 0.5・負け 0)。
  評価項目ごとにも同じく勝率にする。これを score.json の `llm_judge` に書く
- 1 組ごとの結果は data/<song_id>/judge.jsonl に 1 行ずつ残す (報酬モデル RWD-02 の学習データ)

使い方:
    python -m src.judge.judge data/<song_id>/ --audio <曲の音声> \\
        --base-url http://localhost:8000/v1 --model <モデル ID> [--runs <run_id> ...]
        [--temperature 0] [--no-structured]

案 (data/<song_id>/<run_id>/) には frames.json (③) と score.json (④) が要る。
`llm_judge` を書いたあとは、src/reward/record.py で報酬を書き込む。
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from itertools import combinations
from pathlib import Path

from jsonschema import Draft202012Validator

from src.judge.client import (
    JudgeClient,
    OpenAICompatClient,
    audio_part,
    image_part,
    sample_frames,
    text_part,
)
from src.judge.prompt import (
    CRITERIA,
    INTRO,
    QUESTION,
    VERDICT_SCHEMA,
    VIDEO_A,
    VIDEO_B,
    judge_version,
)

MAX_RETRIES = 2
POINTS = {"win": 1.0, "tie": 0.5, "loss": 0.0}
_SWAP = {"A": "B", "B": "A", "tie": "tie"}


class VerdictFormatError(ValueError):
    """モデルの答えが、決めた形 (prompt.VERDICT_SCHEMA) に合わない。"""


def parse_verdict(text: str) -> dict:
    """モデルの答えを読む。```json で囲まれていても読む。形が違えば VerdictFormatError。"""
    body = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text)
    try:
        verdict = json.loads(body)
    except json.JSONDecodeError as e:
        raise VerdictFormatError(f"JSON として読めない: {e}") from e
    errors = list(Draft202012Validator(VERDICT_SCHEMA).iter_errors(verdict))
    if errors:
        raise VerdictFormatError("; ".join(e.message for e in errors))
    return verdict


def build_content(audio: Path, frames_a: list[Path], frames_b: list[Path]) -> list[dict]:
    """1 回の質問: 曲の音声、映像 A の 1 秒 1 コマ、映像 B の 1 秒 1 コマ、問い。"""
    return [
        text_part(INTRO),
        audio_part(audio),
        text_part(VIDEO_A),
        *map(image_part, frames_a),
        text_part(VIDEO_B),
        *map(image_part, frames_b),
        text_part(QUESTION),
    ]


def ask_verdict(client: JudgeClient, content: list[dict], retries: int = MAX_RETRIES) -> dict:
    """答えが決めた形になるまで聞き直す。retries 回聞き直しても駄目なら VerdictFormatError。"""
    for attempt in range(retries + 1):
        try:
            return parse_verdict(client.ask(content))
        except VerdictFormatError:
            if attempt == retries:
                raise
    raise AssertionError("ここには来ない")


def _swap(verdict: dict) -> dict:
    """A と B を入れ替えた判定。"""
    return {
        "winner": _SWAP[verdict["winner"]],
        "criteria": {c: _SWAP[v] for c, v in verdict["criteria"].items()},
        "reason": verdict["reason"],
    }


def _agree(first: str, second: str) -> str:
    return first if first == second else "tie"


def compare(client: JudgeClient, audio: Path, frames_a: list[Path], frames_b: list[Path]) -> dict:
    """案 a と案 b を比べる。winner と criteria は "A" (= a) / "B" (= b) / "tie"。"""
    first = ask_verdict(client, build_content(audio, frames_a, frames_b))
    second = _swap(ask_verdict(client, build_content(audio, frames_b, frames_a)))
    return {
        "winner": _agree(first["winner"], second["winner"]),
        "criteria": {c: _agree(first["criteria"][c], second["criteria"][c]) for c in CRITERIA},
        "reasons": [first["reason"], second["reason"]],
        "order_consistent": first["winner"] == second["winner"],
    }


def _outcome(verdict: str, side: str) -> str:
    if verdict == "tie":
        return "tie"
    return "win" if verdict == side else "loss"


def make_llm_judge(results: list[tuple[dict, str]], version: str) -> dict:
    """1 つの案が出た比較の結果から `llm_judge` を作る。

    results は (compare の結果, その案が "A" と "B" のどちらだったか) の並び。
    """
    if not results:
        raise ValueError("比較の結果がない (同じ曲の案が 2 つ以上要る)")

    def rate(get) -> float:
        return round(sum(POINTS[_outcome(get(r), side)] for r, side in results) / len(results), 3)

    reasons = [r["reasons"][0] for r, _ in results if r["reasons"][0]]
    return {
        "judge_version": version,
        "mode": "pairwise",
        "score": rate(lambda r: r["winner"]),
        "criteria": {c: rate(lambda r, c=c: r["criteria"][c]) for c in CRITERIA},
        "reason": reasons[0] if reasons else "",
    }


def judge_song(
    song_dir: Path,
    audio: Path,
    client: JudgeClient,
    run_ids: list[str] | None = None,
    every_sec: float = 1.0,
) -> dict[str, dict]:
    """同じ曲の案をすべての組で比べ、各案の score.json に `llm_judge` を書く。

    1 組ごとの結果は song_dir/judge.jsonl に追記する。案ごとの `llm_judge` を返す。
    """
    runs = run_ids or sorted(p.name for p in song_dir.iterdir() if (p / "frames.json").is_file())
    if len(runs) < 2:
        raise ValueError(f"{song_dir} に比べられる案 (frames.json のある実行) が 2 つ以上ない")
    frames = {r: sample_frames(song_dir / r / "frames.json", every_sec) for r in runs}
    version = judge_version(client.model)

    results: dict[str, list[tuple[dict, str]]] = {r: [] for r in runs}
    with (song_dir / "judge.jsonl").open("a", encoding="utf-8") as log:
        for a, b in combinations(runs, 2):
            result = compare(client, audio, frames[a], frames[b])
            results[a].append((result, "A"))
            results[b].append((result, "B"))
            line = {
                "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
                "judge_version": version,
                "run_a": a,
                "run_b": b,
                **result,
            }
            log.write(json.dumps(line, ensure_ascii=False) + "\n")

    judged = {}
    for run in runs:
        score_path = song_dir / run / "score.json"
        score = json.loads(score_path.read_text(encoding="utf-8"))
        score["llm_judge"] = judged[run] = make_llm_judge(results[run], version)
        score_path.write_text(
            json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return judged


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="同じ曲の案を LLM 審査役で 2 つずつ比べる")
    parser.add_argument("song_dir", type=Path, help="data/<song_id>/")
    parser.add_argument("--audio", type=Path, required=True, help="曲の音声ファイル")
    parser.add_argument("--base-url", required=True, help="例: http://localhost:8000/v1")
    parser.add_argument("--model", required=True, help="モデル ID")
    parser.add_argument("--runs", nargs="*", help="比べる run_id (省略すると全部)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-structured", action="store_true", help="構造化出力を使わない")
    args = parser.parse_args(argv)
    client = OpenAICompatClient(
        args.base_url, args.model, args.temperature, structured=not args.no_structured
    )
    judged = judge_song(args.song_dir, args.audio, client, args.runs)
    print(json.dumps(judged, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
