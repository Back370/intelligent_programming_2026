from pathlib import Path

import pytest

from src.extract.check import schema_errors
from src.render import build_catalog as bc

LABELS = {
    "sources": {"x": {"license": "CC0", "source": "x.example", "credit": None}},
    "clips": {
        "a_01": {"source": "x", "category": "laser", "tags": ["laser"]},
        "b_01": {"source": "x", "category": "tunnel", "tags": ["tunnel"], "native_bpm": 128},
    },
}


def measured(flow, wrap=0.05, diff=0.04, flash=0.0, duration=12.0, diff_mean=0.05):
    return {
        "resolution": [2048, 1152],
        "fps": 30.0,
        "duration_sec": duration,
        "brightness": 0.4567,
        "flow": flow,
        "diff_median": diff,
        "diff_mean": diff_mean,
        "wrap_diff": wrap,
        "flash": flash,
    }


def test_clip_id_from_file_name():
    assert bc.clip_id(Path("clips/mantissa.xyz_loop_001.mp4")) == "mantissa_xyz_loop_001"
    assert bc.clip_id(Path("Laser Sweep-02.mp4")) == "laser_sweep_02"


def test_rank01():
    assert bc.rank01([0.3, 0.1, 0.2]) == [1.0, 0.0, 0.5]
    assert bc.rank01([0.1, 0.1, 0.3]) == [0.25, 0.25, 1.0]
    assert bc.rank01([0.7]) == [0.5]


@pytest.mark.parametrize(
    "wrap, diff, expected",
    [(0.05, 0.04, True), (0.2, 0.04, False), (0.009, 0.0, True), (0.02, 0.0, False)],
)
def test_is_seamless(wrap, diff, expected):
    assert bc.is_seamless(measured(0.1, wrap=wrap, diff=diff)) is expected


def test_make_catalog_matches_schema():
    cat = bc.make_catalog(
        {"a_01": measured(0.02, flash=1.5), "b_01": measured(0.01, wrap=0.5, diff_mean=0.08)},
        {"a_01": "clips/a_01.mp4", "b_01": "clips/b_01.mp4"},
        LABELS,
    )
    assert schema_errors(cat, "clip_catalog.schema.json") == []
    a, b = cat["clips"]
    assert (a["id"], a["motion"], a["flash"], a["seamless"]) == ("a_01", 1.0, 1.5, True)
    assert (b["motion"], b["seamless"], b["native_bpm"]) == (0.0, False, 128)
    assert (a["change"], b["change"]) == (0.0, 1.0)  # 動きとは別に、変化の順位を付ける
    assert a["loop_bars"] == 6.0  # 12 秒 × 120 BPM / 240
    assert b["loop_bars"] == 6.4  # 12 秒 × 128 BPM / 240
    assert a["license"] == "CC0" and a["source"] == "x.example"


def test_make_catalog_requires_labels_for_every_clip():
    with pytest.raises(ValueError, match="c_01"):
        bc.make_catalog({"c_01": measured(0.1)}, {"c_01": "clips/c_01.mp4"}, LABELS)


def test_labels_file_covers_known_categories():
    import json

    from src.policy.actions import CATEGORIES

    labels = json.loads(Path("catalog/clip_labels.json").read_text(encoding="utf-8"))
    for clip in labels["clips"].values():
        assert clip["category"] in CATEGORIES
        assert clip["source"] in labels["sources"]
