"""抽出の計算のうち librosa を使わない部分 (CI でも動かす)。"""

import numpy as np
import pytest

from src.extract import extract_params as ep


def test_normalize_uses_5_to_95_percentile():
    x = np.arange(101, dtype=float)  # 5 パーセンタイル = 5、95 パーセンタイル = 95
    y = ep.normalize(x)
    assert y[5] == pytest.approx(0.0)
    assert y[50] == pytest.approx(0.5)
    assert y[95] == pytest.approx(1.0)
    assert y.min() == 0.0 and y.max() == 1.0


def test_normalize_constant_is_zero():
    assert (ep.normalize(np.full(10, 3.0)) == 0).all()


def test_decay_envelope_holds_peak_and_decays():
    y = ep.decay_envelope(np.array([0.0, 1.0, 0.0, 0.0, 0.5]), decay=0.5)
    assert y.tolist() == [0.0, 1.0, 0.5, 0.25, 0.5]


@pytest.mark.parametrize(
    "first_downbeat, bar_sec, expected",
    [
        (0.0, 2.0, 0.0),
        (0.25, 2.0, 0.25),
        (2.3, 2.0, 0.3),  # 最初に見つかった頭が 2 小節目でも、さかのぼって 0 番の頭を求める
        (1.97, 2.0, 0.0),  # 曲の頭のわずかに前に頭があるときは 0 にそろえる
    ],
)
def test_bar_offset(first_downbeat, bar_sec, expected):
    assert ep.bar_offset(first_downbeat, bar_sec) == pytest.approx(expected)


@pytest.mark.parametrize(
    "energy, expected",
    [
        ([0.1, 0.3, 0.5, 0.7], "rising"),
        ([0.7, 0.5, 0.3, 0.1], "falling"),
        ([0.5, 0.52, 0.49, 0.5], "flat"),
        ([0.5], "flat"),
    ],
)
def test_trend_of(energy, expected):
    assert ep.trend_of(np.array(energy)) == expected


def test_label_sections_typical_edm():
    energies = [0.05, 0.68, 0.98, 0.14, 0.69, 0.98, 0.5]
    trends = ["flat", "rising", "flat", "flat", "rising", "flat", "falling"]
    assert ep.label_sections(energies, trends) == [
        "intro",
        "build",
        "drop",
        "break",
        "build",
        "drop",
        "outro",
    ]


def test_label_sections_build_louder_than_drop_threshold_is_still_build():
    # build は drop の直前で 0.7 を超えることがある
    assert ep.label_sections([0.2, 0.75, 1.0], ["flat", "rising", "flat"])[1] == "build"


def test_label_sections_drop_only_near_the_loudest():
    # 0.75 は 0.7 を超えるが、最も高い区間 (1.0) から離れているので drop にしない
    labels = ep.label_sections([0.2, 0.75, 1.0, 0.3], ["flat", "flat", "flat", "flat"])
    assert labels == ["intro", "build", "drop", "outro"]


def test_label_sections_middle_without_drop():
    labels = ep.label_sections([0.1, 0.5, 0.2, 0.5, 0.1], ["flat"] * 5)
    assert labels == ["intro", "verse", "break", "verse", "outro"]


def test_label_sections_single_section():
    assert ep.label_sections([0.3], ["flat"]) == ["intro"]
    assert ep.label_sections([0.9], ["flat"]) == ["drop"]


def test_split_silent_tail_makes_outro_after_drop():
    """drop のまま無音の 2 小節で終わる曲は、その 2 小節を outro に分ける。"""
    rms = np.array([0.1, 0.2, 0.7, 0.8, 0.7, 0.6, 0.01, 0.0])
    spans, labels = ep.split_silent_tail([(0, 2), (2, 8)], ["intro", "drop"], rms)
    assert spans == [(0, 2), (2, 6), (6, 8)]
    assert labels == ["intro", "drop", "outro"]


def test_split_silent_tail_keeps_outro_and_sound_to_the_end():
    rms = np.array([0.7, 0.8, 0.3, 0.0])
    # もともと outro で終わる
    assert ep.split_silent_tail([(0, 2), (2, 4)], ["drop", "outro"], rms)[1] == ["drop", "outro"]
    # 最後まで鳴っている
    loud = np.array([0.7, 0.8, 0.6, 0.5])
    assert ep.split_silent_tail([(0, 4)], ["drop"], loud) == ([(0, 4)], ["drop"])
    # 最後の区間が全部無音なら分けない
    assert ep.split_silent_tail([(0, 2), (2, 4)], ["drop", "break"], np.zeros(4))[1] == [
        "drop",
        "break",
    ]


def test_pick_boundaries_prefers_phrase_heads_and_keeps_min_length():
    nov = np.zeros(32)
    nov[8], nov[9], nov[16], nov[18], nov[24] = 1.0, 0.9, 1.0, 1.2, 0.2
    # 18 は 4 小節の頭でないので重みが半分 (0.6) になり、16 が選ばれる
    assert ep.pick_boundaries(nov, phrase_phase=0, min_len=4) == [8, 16]


def test_pick_boundaries_short_song_has_none():
    assert ep.pick_boundaries(np.ones(6), phrase_phase=0, min_len=4) == []


def test_dump_curves_puts_one_key_per_line():
    text = ep.dump_curves({"schema_version": "curves-1", "kick": [0.1, 0.2]})
    assert text.splitlines() == ["{", '  "schema_version": "curves-1",', '  "kick": [0.1,0.2]', "}"]
