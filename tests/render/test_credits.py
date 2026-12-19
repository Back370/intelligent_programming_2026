import json
from pathlib import Path

import pytest

from src.render import credits

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def clip(cid, source="x.example", license="CC0", credit=None):
    return {"id": cid, "source": source, "license": license, "credit": credit}


CATALOG = {
    "catalog_version": "cat-v1",
    "clips": [
        clip("b_01"),
        clip("a_01"),
        clip("c_01", source="y.example", license="CC BY 4.0", credit="Y"),
    ],
}


def test_groups_by_source_license_and_credit():
    groups = credits.credit_groups(CATALOG)
    assert [(g["source"], g["clips"]) for g in groups] == [
        ("x.example", ["a_01", "b_01"]),
        ("y.example", ["c_01"]),
    ]


def test_only_used_clips():
    groups = credits.credit_groups(CATALOG, only={"c_01"})
    assert [g["clips"] for g in groups] == [["c_01"]]
    with pytest.raises(ValueError, match="z_01"):
        credits.credit_groups(CATALOG, only={"z_01"})


def test_used_clip_ids_from_envelope_and_bare_sheet():
    doc = json.loads((EXAMPLES / "cue_envelope_example.json").read_text(encoding="utf-8"))
    ids = credits.used_clip_ids([doc, doc["cue_sheet"]])
    assert "laser_sweep_01" in ids and "kaleido_slow_01" in ids
    assert "circle_pulse_01" not in ids  # 例のキューシートでは使っていない


def test_markdown_marks_cc_by_as_modified():
    md = credits.to_markdown(credits.credit_groups(CATALOG), "cat-v1", used_only=False)
    rows = [line for line in md.splitlines() if line.startswith("| y.example")]
    assert rows and credits.MODIFIED_NOTE in rows[0] and "| Y |" in rows[0]
    assert "| x.example | CC0 | — | 2 | — |" in md
    assert "3 本" in md


def test_write_credits_rejects_cc_by_without_credit(tmp_path):
    bad = {"catalog_version": "cat-v1", "clips": [clip("d_01", license="CC BY 4.0")]}
    path = tmp_path / "cat.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="CC BY"):
        credits.write_credits(path, tmp_path / "CREDITS.md")


def test_write_credits_for_real_catalog(tmp_path):
    out = credits.write_credits(Path("catalog/clip_catalog.json"), tmp_path / "CREDITS.md")
    text = out.read_text(encoding="utf-8")
    assert "mantissa.xyz" in text and "CC0" in text


def test_compact_ids():
    ids = ["loop_003", "loop_001", "loop_002", "loop_010", "other", "x_1", "y_2"]
    assert credits.compact_ids(ids) == ["loop_001〜003", "loop_010", "other", "x_1", "y_2"]
