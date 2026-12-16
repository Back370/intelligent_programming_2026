"""方策のテストで使う素材カタログと brief.json (手書き)。

本物の catalog/clip_catalog.json (B が作る) と brief.json (EXT-01) がなくても方策を試せるように、
cat-v1 と brief-1 の形をまねて作る。
"""

import random

import pytest


def _clip(id_, category, motion, brightness, flash):
    return {
        "id": id_,
        "file": f"clips/{id_}.mp4",
        "category": category,
        "tags": [category],
        "motion": motion,
        "brightness": brightness,
        "flash": flash,
        "loop_bars": 2,
        "native_bpm": 120,
        "seamless": True,
        "resolution": [1920, 1080],
        "license": "CC0",
        "source": "test",
        "credit": None,
    }


CLIPS = [
    _clip("kaleido_slow_01", "kaleidoscope", 0.15, 0.5, 0.0),
    _clip("kaleido_slow_02", "kaleidoscope", 0.25, 0.6, 0.1),
    _clip("particles_drift_01", "particles", 0.2, 0.3, 0.0),
    _clip("circle_pulse_01", "circle", 0.4, 0.5, 0.3),
    _clip("geometric_grid_01", "geometric", 0.5, 0.6, 0.2),
    _clip("tunnel_accel_01", "tunnel", 0.65, 0.5, 0.2),
    _clip("laser_sweep_01", "laser", 0.9, 0.8, 0.4),
    _clip("laser_sweep_02", "laser", 0.85, 0.7, 0.5),
    _clip("strobe_hit_01", "strobe", 0.95, 0.9, 2.0),
    _clip("glitch_burst_01", "glitch", 0.8, 0.6, 1.0),
]


def make_section(id_, label, start, end, energy, trend="flat"):
    return {
        "id": id_,
        "label": label,
        "bars": [start, end],
        "start_sec": 0.0,
        "end_sec": 0.0,
        "energy": energy,
        "trend": trend,
        "low": energy,
        "high": energy,
        "brightness": 0.5,
        "density": energy,
    }


def make_brief(sections, bpm=128.04, song_id="3f2a9c1b7d4e"):
    """区間の一覧から brief.json を作る。曲の小節数は最後の区間の終わりから決める。"""
    n_bars = sections[-1]["bars"][1] + 1
    bar_sec = round(240 / bpm, 3)
    return {
        "schema_version": "brief-1",
        "song_id": song_id,
        "analyzer": {"method": "test", "version": "test"},
        "duration_sec": round(n_bars * bar_sec, 3),
        "bpm": bpm,
        "time_signature": "4/4",
        "n_bars": n_bars,
        "bar_sec": bar_sec,
        "sections": sections,
    }


def random_brief(rng: random.Random) -> dict:
    """区間の数・長さ (1〜12 小節)・種類・エネルギー・BPM がばらばらの brief.json。"""
    labels = ["intro", "build", "drop", "break", "verse", "outro"]
    sections, bar = [], 0
    for i in range(rng.randint(1, 8)):
        length = rng.randint(1, 12)
        sections.append(
            make_section(
                f"s{i}",
                rng.choice(labels),
                bar,
                bar + length - 1,
                round(rng.random(), 3),
                rng.choice(["rising", "flat", "falling"]),
            )
        )
        bar += length
    return make_brief(sections, bpm=round(rng.uniform(70, 180), 2))


@pytest.fixture
def catalog() -> dict:
    return {"catalog_version": "cat-v1", "clips": [dict(c) for c in CLIPS]}


@pytest.fixture
def brief() -> dict:
    """examples/cue_sheet_example.json と同じ区切りの曲 (49 小節)。"""
    return make_brief(
        [
            make_section("s0", "intro", 0, 7, 0.23),
            make_section("s1", "build", 8, 15, 0.55, "rising"),
            make_section("s2", "drop", 16, 31, 0.95),
            make_section("s3", "break", 32, 39, 0.3, "falling"),
            make_section("s4", "outro", 40, 48, 0.15, "falling"),
        ]
    )
