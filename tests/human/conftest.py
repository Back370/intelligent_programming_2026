"""人の比較評価のテストで使う、実行のフォルダと session。"""

import json
from pathlib import Path

import pytest

from src.human import review


def write_run(song_dir: Path, run_id: str, version: str, total: float, checkpoint=None):
    run = song_dir / run_id
    run.mkdir(parents=True)
    policy = {"algo": "x", "version": version}
    if checkpoint:
        policy["checkpoint"] = checkpoint
    (run / "cue.json").write_text(json.dumps({"policy": policy}))
    metrics = dict.fromkeys(review.METRICS, total)
    (run / "score.json").write_text(json.dumps({"total": total, "metrics": metrics}))
    return run


@pytest.fixture
def session(tmp_path):
    """3 案 (rule 0.7・random 0.5・rl 0.8) の 1 曲の組と manifest.json。"""
    song = tmp_path / "data" / "songA"
    runs = {
        "rule-v2": write_run(song, "r1", "rule-v2", 0.7),
        "random-v1": write_run(song, "r2", "random-v1", 0.5),
        "ppo@400k": write_run(song, "r3", "ppo", 0.8, checkpoint="400k"),
    }
    write_run(song, "r4", "random-v1", 0.1)  # 同じ方策の 2 つめは使わない
    found = review.find_runs(song, list(runs))
    assert {k: v.name for k, v in found.items()} == {k: v.name for k, v in runs.items()}
    pairs = review.make_pairs("songA", found, 10.0, 40.0)
    manifest = {"session": "s1", "policies": list(runs), "window_sec": 40, "pairs": pairs}
    out = tmp_path / "human" / "s1"
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(manifest))
    return out, manifest
