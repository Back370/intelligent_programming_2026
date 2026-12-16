import json
from pathlib import Path

import pytest

from src.policy.validate_cue import main, validate_cue_document, validate_cue_sheet

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture
def sheet() -> dict:
    return json.loads((EXAMPLES / "cue_sheet_example.json").read_text(encoding="utf-8"))


@pytest.fixture
def brief(sheet) -> dict:
    """手書きのキューシートと同じ区切りの brief.json。"""
    return {
        "schema_version": "brief-1",
        "song_id": "3f2a9c1b7d4e",
        "n_bars": 49,
        "bpm": 128.04,
        "bar_sec": 1.874,
        "sections": [
            {"id": s["id"], "label": s["label"], "bars": s["bars"]} for s in sheet["sections"]
        ],
    }


def cue_at(sheet: dict, section_id: str, k: int) -> dict:
    return next(s for s in sheet["sections"] if s["id"] == section_id)["cues"][k]


def test_example_passes(sheet, brief):
    assert validate_cue_sheet(sheet, brief=brief) == []


def test_envelope_example_passes(brief):
    doc = json.loads((EXAMPLES / "cue_envelope_example.json").read_text(encoding="utf-8"))
    assert validate_cue_document(doc, brief=brief) == []


def test_schema_error_stops_before_structure_checks(sheet):
    cue_at(sheet, "s0", 0)["speed"] = 3

    errors = validate_cue_sheet(sheet)

    assert len(errors) == 1
    assert errors[0].startswith("/sections/0/cues/0/speed")


def test_gap_between_cues(sheet):
    cue_at(sheet, "s2", 1)["bar"] = 21

    assert any("隙間か重なり" in e for e in validate_cue_sheet(sheet))


def test_cues_must_fill_section(sheet):
    cue_at(sheet, "s2", 3)["n_bars"] = 3

    assert any("区間の終わり" in e for e in validate_cue_sheet(sheet))


def test_sections_must_reach_end_of_song(sheet):
    sheet["global"]["n_bars"] = 50

    assert any("n_bars=50" in e for e in validate_cue_sheet(sheet))


def test_clip_must_be_a_candidate(sheet):
    cue = cue_at(sheet, "s2", 1)
    cue["clip"] = "kaleido_slow_01"  # drop の候補にない

    assert any("区間の候補にない" in e for e in validate_cue_sheet(sheet))


def test_clip_held_less_than_two_bars(sheet):
    # outro の最後の 1 小節だけ別の素材に切り替える
    cue = cue_at(sheet, "s4", 2)
    cue["clip"] = "circle_pulse_01"
    cue["transition"] = {"type": "cut", "beats": 0}

    errors = validate_cue_sheet(sheet)

    assert errors == ["s4.cues[2]: 素材 circle_pulse_01 が 1 小節で切り替わる (最低 2 小節)"]


def test_short_cue_is_fine_when_clip_continues(sheet):
    # 例の outro は最後の 1 小節も同じ素材を続けているので通る
    assert cue_at(sheet, "s4", 2)["n_bars"] == 1
    assert validate_cue_sheet(sheet) == []


def test_continuing_clip_needs_none_transition(sheet):
    cue_at(sheet, "s1", 1)["transition"] = {"type": "cut", "beats": 0}

    assert any("同じ素材 tunnel_accel_01 を続けるのに" in e for e in validate_cue_sheet(sheet))


def test_switching_clip_cannot_use_none(sheet):
    cue_at(sheet, "s0", 1)["transition"] = {"type": "none", "beats": 0}

    assert any("切替方が none" in e for e in validate_cue_sheet(sheet))


def test_first_cue_uses_none(sheet):
    cue_at(sheet, "s0", 0)["transition"] = {"type": "cut", "beats": 0}

    assert any("曲の最初の cue" in e for e in validate_cue_sheet(sheet))


def test_cut_cannot_take_beats(sheet):
    cue_at(sheet, "s2", 0)["transition"] = {"type": "cut", "beats": 2}

    assert validate_cue_sheet(sheet) != []


def test_unknown_effect_driver(sheet):
    cue_at(sheet, "s2", 0)["effects"][0]["driver"] = "centroid"

    assert validate_cue_sheet(sheet) != []


def test_sections_must_match_brief(sheet, brief):
    brief["sections"][2]["label"] = "build"

    assert any("brief と違う" in e for e in validate_cue_sheet(sheet, brief=brief))


def test_candidates_must_be_in_catalog(sheet):
    ids = {c for s in sheet["sections"] for c in s["candidates"]} - {"laser_sweep_02"}
    catalog = {"clips": [{"id": i} for i in ids]}

    assert validate_cue_sheet(sheet, catalog=catalog) == [
        "s2: 候補の素材 laser_sweep_02 が素材カタログにない"
    ]


def test_envelope_song_id_must_match_brief(brief):
    doc = json.loads((EXAMPLES / "cue_envelope_example.json").read_text(encoding="utf-8"))
    doc["song_id"] = "000000000000"

    assert any("song_id" in e for e in validate_cue_document(doc, brief=brief))


def test_cli_exit_codes(sheet, tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(sheet), encoding="utf-8")
    cue_at(sheet, "s2", 1)["bar"] = 21
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(sheet), encoding="utf-8")

    assert main([str(good)]) == 0
    assert main([str(bad)]) == 1
