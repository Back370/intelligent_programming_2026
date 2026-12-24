"""1 回の実行の採点結果に報酬を書き込み、ログに残す (RWD-01)。docs/data_model.md §4・§5。

data/<song_id>/<run_id>/ の cue.json (A) と score.json (B のルール評価 + A の llm_judge) を読み、
score.json に `reward` を追記して書き戻し、log-3 の 1 行を logs/YYYYMMDD.jsonl に足す。
ログが検証を通らなければ、score.json も書き換えずに止める。

使い方:
    python -m src.reward.record data/<song_id>/<run_id>/ --phase eval \\
        [--alpha 1.0] [--source real] [--episode N] [--logs-dir logs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.reward.combine import DEFAULT_ALPHA, SOURCES, with_reward
from src.reward.fast_peak import FAST_PEAK_WEIGHT, fast_peak_bonus
from src.reward.log import LOGS_DIR, PHASES, append_log, log_errors, make_log_record
from src.reward.slow_drop import SLOW_DROP_WEIGHT, slow_drop_penalty


def record_run(
    run_dir: Path,
    phase: str,
    alpha: float = DEFAULT_ALPHA,
    source: str = "real",
    episode: int | None = None,
    logs_dir: Path = LOGS_DIR,
    slow_drop_weight: float = SLOW_DROP_WEIGHT,
    fast_peak_weight: float = FAST_PEAK_WEIGHT,
) -> tuple[Path, Path]:
    """run_dir の score.json に報酬を書き込んでログに足し、(score.json, ログ) のパスを返す。"""
    cue = json.loads((run_dir / "cue.json").read_text(encoding="utf-8"))
    score_path = run_dir / "score.json"
    score = json.loads(score_path.read_text(encoding="utf-8"))
    score = with_reward(
        score,
        alpha,
        source,
        penalty=slow_drop_penalty(cue["cue_sheet"], slow_drop_weight),
        bonus=fast_peak_bonus(cue["cue_sheet"], score["timeline"], fast_peak_weight),
    )

    record = make_log_record(cue, score, phase, episode=episode)
    errors = log_errors(record)
    if errors:
        raise ValueError(f"{run_dir} の採点結果をログに残せない:\n" + "\n".join(errors))

    score_path.write_text(json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return score_path, append_log(record, logs_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="score.json に報酬を書き込み、ログに残す")
    parser.add_argument("run_dir", type=Path, help="cue.json と score.json のある場所")
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="ルール評価の割合")
    parser.add_argument("--source", choices=SOURCES, default="real")
    parser.add_argument("--episode", type=int, default=None, help="学習の通し番号")
    parser.add_argument("--logs-dir", type=Path, default=LOGS_DIR)
    args = parser.parse_args(argv)
    score_path, log_file = record_run(
        args.run_dir, args.phase, args.alpha, args.source, args.episode, args.logs_dir
    )
    print(score_path)
    print(log_file)


if __name__ == "__main__":
    main()
