"""ログ (log-3) の書き出し (RWD-01)。docs/data_model.md §5。

1 エピソード = 1 行の JSONL を `logs/YYYYMMDD.jsonl` に追記する。日付は記録した時刻 (`ts`)
の日付。書く前に log.schema.json と score.schema.json で検証し、通らなければ書かずに止める
(docs/testing.md §0 の 1)。
"""

from __future__ import annotations

import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "schemas"
LOGS_DIR = Path("logs")
PHASES = ("rollout", "eval", "judge", "live")


@lru_cache(maxsize=1)
def _registry() -> Registry:
    resources = []
    for path in SCHEMAS_DIR.glob("*.schema.json"):
        schema = json.loads(path.read_text(encoding="utf-8"))
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return Registry().with_resources(resources)


def schema_errors(doc: dict, schema_id: str) -> list[str]:
    """doc を schemas/<schema_id> で検証し、違反を `/パス: 内容` の形で返す。"""
    validator = Draft202012Validator(_registry().contents(schema_id), registry=_registry())
    errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
    return [f"/{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errors]


def make_log_record(
    cue: dict,
    score: dict,
    phase: str,
    episode: int | None = None,
    ts: datetime | None = None,
) -> dict:
    """cue.json (cue-envelope-2) と score.json (score-2) から、ログの 1 行を作る。

    ts はタイムゾーン付きの時刻 (省略すると今の時刻)。
    episode は学習の通し番号で、学習以外では省略する。
    """
    if phase not in PHASES:
        raise ValueError(f"phase は {PHASES} のどれか: {phase!r}")
    for key in ("song_id", "run_id"):
        if cue[key] != score[key]:
            raise ValueError(f"cue.json と score.json の {key} が違う: {cue[key]} != {score[key]}")
    ts = ts or datetime.now().astimezone()
    if ts.tzinfo is None:
        raise ValueError("ts にはタイムゾーンを付ける")

    judge = score.get("llm_judge")
    record = {
        "schema_version": "log-3",
        "ts": ts.isoformat(timespec="seconds"),
        "run_id": cue["run_id"],
        "song_id": cue["song_id"],
        "phase": phase,
        "planner": cue["planner"],
        "policy": dict(cue["policy"]),
        "scoring_version": score["scoring_version"],
        "judge_version": judge["judge_version"] if judge is not None else None,
        "catalog_version": cue["catalog_version"],
        "cue_sheet": cue["cue_sheet"],
        "score": score,
    }
    if episode is not None:
        record["episode"] = episode
    return record


def log_path(record: dict, logs_dir: Path = LOGS_DIR) -> Path:
    """ログの 1 行を書くファイル (`logs_dir/YYYYMMDD.jsonl`)。"""
    ts = datetime.fromisoformat(record["ts"].replace("Z", "+00:00"))
    return logs_dir / f"{ts:%Y%m%d}.jsonl"


def log_errors(record: dict) -> list[str]:
    """ログの 1 行を log-3 で、中の score を score-2 で検証し、違反を返す。"""
    errors = schema_errors(record, "log.schema.json")
    return errors + [
        f"/score{e}" for e in schema_errors(record.get("score", {}), "score.schema.json")
    ]


def append_log(record: dict, logs_dir: Path = LOGS_DIR) -> Path:
    """ログの 1 行を検証してから追記し、書いたファイルのパスを返す。"""
    errors = log_errors(record)
    if errors:
        raise ValueError("ログが log-3 / score-2 の形に合わない:\n" + "\n".join(errors))

    path = log_path(record, logs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    return path
