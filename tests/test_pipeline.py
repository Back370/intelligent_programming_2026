import hashlib
import json
import re
from datetime import datetime

import pytest

from src import pipeline
from tests.policy.conftest import CLIPS, make_brief, make_section


def test_song_id_is_first_12_chars_of_sha1(tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"dummy audio bytes")

    song_id = pipeline.make_song_id(audio)

    assert song_id == hashlib.sha1(b"dummy audio bytes").hexdigest()[:12]


def test_run_id_format():
    run_id = pipeline.make_run_id(datetime(2026, 12, 14, 15, 30, 12))

    assert re.fullmatch(r"20261214-153012-[0-9a-f]{4}", run_id)


def test_run_rejects_unknown_planner(tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"x")

    with pytest.raises(ValueError):
        pipeline.run(audio, planner="llm", data_dir=tmp_path / "data")


def test_plan_writes_cue_json(tmp_path):
    brief = make_brief(
        [make_section("s0", "intro", 0, 7, 0.2), make_section("s1", "drop", 8, 15, 0.9)]
    )
    brief_path, catalog_path = tmp_path / "brief.json", tmp_path / "clip_catalog.json"
    brief_path.write_text(json.dumps(brief), encoding="utf-8")
    catalog_path.write_text(json.dumps(CLIPS), encoding="utf-8")
    run_dir = tmp_path / "20261214-153012-a1b2"

    cue_path = pipeline.plan(brief_path, catalog_path, run_dir, "rule")

    doc = json.loads(cue_path.read_text(encoding="utf-8"))
    assert (doc["schema_version"], doc["planner"]) == ("cue-envelope-2", "rule")


@pytest.mark.parametrize("order", [None, "海っぽく"])
def test_run_translates_order_first_and_passes_it_to_plan(tmp_path, monkeypatch, order):
    """注文があるときだけ、いちばん先に訳して ② に渡す。なければ LLM を呼ぶ段を通らない。"""
    calls = []

    def stage(name, result):
        def fake(*args, **_):
            calls.append((name, args))
            return result

        return fake

    monkeypatch.setattr(pipeline, "translate_order", stage("order", "theme.json"))
    monkeypatch.setattr(pipeline, "extract", stage("extract", ("brief.json", "curves.json")))
    monkeypatch.setattr(pipeline, "plan", stage("plan", "cue.json"))
    monkeypatch.setattr(pipeline, "render", stage("render", "frames.json"))
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"x")

    pipeline.run(audio, data_dir=tmp_path / "data", play_audio=False, order=order)

    names = [name for name, _ in calls]
    assert names == (["order"] if order else []) + ["extract", "plan", "render"]
    assert dict(calls)["plan"][-1] == ("theme.json" if order else None)
