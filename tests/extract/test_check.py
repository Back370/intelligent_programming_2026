import copy
import json
from pathlib import Path

import pytest

from src.extract.check import brief_errors, curves_errors, song_errors

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def load(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def test_examples_pass():
    assert brief_errors(load("brief_example.json")) == []
    assert curves_errors(load("curves_example.json")) == []


def test_brief_rejects_gap_between_sections():
    brief = load("brief_example.json")
    brief["sections"][1]["bars"][0] += 1
    assert any("小節 8 から始まるはず" in e for e in brief_errors(brief))


def test_brief_rejects_sections_not_reaching_the_end():
    brief = load("brief_example.json")
    brief["n_bars"] += 1
    assert brief_errors(brief)


def test_brief_rejects_wrong_section_id():
    brief = load("brief_example.json")
    brief["sections"][2]["id"] = "s7"
    assert any("s2" in e for e in brief_errors(brief))


def test_brief_rejects_bar_sec_not_matching_bpm():
    brief = load("brief_example.json")
    brief["bar_sec"] = 2.0
    assert any("bar_sec" in e for e in brief_errors(brief))


@pytest.mark.parametrize("key", ["kick", "beats", "beat_phase"])
def test_curves_rejects_array_of_wrong_length(key):
    curves = load("curves_example.json")
    curves[key] = curves[key][:-1]
    assert any(key in e for e in curves_errors(curves))


def test_curves_rejects_wrong_n_frames():
    curves = load("curves_example.json")
    curves["duration_sec"] = 2.5
    assert any("n_frames" in e for e in curves_errors(curves))


def test_song_errors_catch_mismatched_song():
    brief, curves = load("brief_example.json"), load("curves_example.json")
    errors = song_errors(brief, curves)
    assert any("song_id" in e for e in errors)
    assert any("duration_sec" in e for e in errors)


def test_song_errors_accept_matching_pair():
    brief = load("brief_example.json")
    curves = copy.deepcopy(load("curves_example.json"))
    curves.update(song_id=brief["song_id"], duration_sec=brief["duration_sec"], bar_offset_sec=0.0)
    assert song_errors(brief, curves) == []
