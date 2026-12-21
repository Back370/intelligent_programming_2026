"""実行の記録 (src/trace.py)。"""

import json

import numpy as np
import pytest

from src import trace


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_does_nothing_when_not_recording(tmp_path):
    assert not trace.active()
    trace.record("x", a=1)
    trace.note(a=1)
    assert trace.take_notes() == {}
    with trace.recording(None) as rec, trace.stage("extract"):
        assert rec is None and not trace.active()
    assert list(tmp_path.iterdir()) == []


def test_records_stages_events_and_outputs(tmp_path):
    out = tmp_path / "trace"
    with trace.recording(out, meta={"planner": "rule", "audio": tmp_path / "a.wav"}):
        assert trace.active()
        with trace.stage("extract"):
            trace.record("grid", bpm=np.float64(128.000049), beats=np.array([1, 2]))
            trace.output("brief", tmp_path / "brief.json")
        with trace.stage("plan"):
            trace.note(rule={"why": "合う"})
            trace.note(reward=0.5)
            trace.record("step", step=0, **trace.take_notes())
    assert not trace.active()

    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "done"
    assert run["meta"] == {"planner": "rule", "audio": str(tmp_path / "a.wav")}
    assert [(s["name"], s["status"]) for s in run["stages"]] == [
        ("extract", "done"),
        ("plan", "done"),
    ]
    assert run["outputs"] == {"brief": str(tmp_path / "brief.json")}
    assert set(run["guide"]) >= {"run.json", "extract.jsonl", "plan.jsonl", "render.jsonl"}

    [grid] = _lines(out / "extract.jsonl")
    assert (grid["event"], grid["bpm"], grid["beats"]) == ("grid", 128.0, [1, 2])
    assert grid["t"] >= 0
    [step] = _lines(out / "plan.jsonl")
    assert step == {
        "t": step["t"],
        "event": "step",
        "step": 0,
        "rule": {"why": "合う"},
        "reward": 0.5,
    }


def test_failure_is_recorded(tmp_path):
    out = tmp_path / "trace"
    with pytest.raises(RuntimeError), trace.recording(out), trace.stage("render"):
        raise RuntimeError("素材がない")

    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "failed"
    assert "素材がない" in run["error"] and "RuntimeError" in run["traceback"]
    assert run["stages"][0]["status"] == "failed"


def test_recording_again_replaces_old_events(tmp_path):
    out = tmp_path / "trace"
    for n in (1, 2):
        with trace.recording(out), trace.stage("plan"):
            trace.record("step", n=n)
    assert [e["n"] for e in _lines(out / "plan.jsonl")] == [2]


def test_clean_makes_json_values():
    cleaned = trace.clean({"a": np.int64(3), "b": (np.float32(0.5), float("nan")), 1: np.bool_(1)})
    assert cleaned == {"a": 3, "b": [0.5, "nan"], "1": True}
