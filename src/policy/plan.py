"""② 方策を 1 曲ぶん動かして、cue.json (cue-envelope-2) を書く。docs/data_model.md §3。

src/pipeline.py の plan() から呼ぶ。書き出す前に validate_cue.py で検査し、
通らなければ書かずに止める (docs/testing.md §0 の 1)。

使い方:
    python -m src.policy.plan data/<song_id>/brief.json data/<song_id>/<run_id>/ \\
        [--catalog catalog/clip_catalog.json] [--planner rule] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.policy.baselines import RandomPolicy, rule_policy, run_episode
from src.policy.env import CueSheetEnv
from src.policy.validate_cue import validate_cue_document

DEFAULT_CATALOG_VERSION = "cat-v1"
POLICY_INFO = {
    "random": {"algo": "random", "version": "random-v1", "checkpoint": None},
    "rule": {"algo": "rule", "version": "rule-v1", "checkpoint": None},
}


def catalog_version(catalog: list | dict) -> str:
    """素材カタログの版。{"catalog_version": ..., "clips": [...]} の形なら、その値を使う。"""
    if isinstance(catalog, dict):
        return catalog.get("catalog_version", DEFAULT_CATALOG_VERSION)
    return DEFAULT_CATALOG_VERSION


def make_cue_document(
    brief: dict, catalog: list | dict, planner: str, run_id: str, seed: int | None = None
) -> dict:
    """cue.json (cue-envelope-2) の中身を作り、構成の検査を通ったものを返す。"""
    if planner == "rl":
        raise NotImplementedError("学習した方策 (rl) は POL-03 で実装する")
    if planner not in POLICY_INFO:
        raise ValueError(f"planner は rl / random / rule のどれか: {planner!r}")

    policy = RandomPolicy(seed) if planner == "random" else rule_policy
    sheet = run_episode(CueSheetEnv(brief, catalog), policy, seed=seed)
    doc = {
        "schema_version": "cue-envelope-2",
        "song_id": brief["song_id"],
        "run_id": run_id,
        "planner": planner,
        "policy": dict(POLICY_INFO[planner]),
        "catalog_version": catalog_version(catalog),
        "cue_sheet": sheet,
    }
    errors = validate_cue_document(doc, brief=brief, catalog=catalog)
    if errors:
        raise ValueError("書いたキューシートが検査を通らない:\n" + "\n".join(errors))
    return doc


def write_cue(
    brief_path: Path, catalog_path: Path, run_dir: Path, planner: str, seed: int | None = None
) -> Path:
    """run_dir/cue.json を書き、そのパスを返す。run_id は run_dir の名前。"""
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    doc = make_cue_document(brief, catalog, planner, run_id=run_dir.name, seed=seed)

    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "cue.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="方策でキューシートを書き、cue.json に保存する")
    parser.add_argument("brief", type=Path, help="brief.json")
    parser.add_argument("run_dir", type=Path, help="出力先 (data/<song_id>/<run_id>/)")
    parser.add_argument("--catalog", type=Path, default=Path("catalog/clip_catalog.json"))
    parser.add_argument("--planner", choices=("random", "rule"), default="rule")
    parser.add_argument("--seed", type=int, default=None, help="random のときの乱数の種")
    args = parser.parse_args(argv)
    print(write_cue(args.brief, args.catalog, args.run_dir, args.planner, seed=args.seed))


if __name__ == "__main__":
    main()
