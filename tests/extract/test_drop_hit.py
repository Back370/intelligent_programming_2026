"""drop_hit.find_hit のテスト。librosa は使わない。"""

import numpy as np
import pytest

from src.extract.drop_hit import find_hit

DT = 0.005
BEAT = 0.5


def bass_from(hit_sec, quiet=1e-3, loud=1.0, length=40.0):
    t = np.arange(0, length, DT)
    return np.where(t < hit_sec, quiet, loud)


@pytest.mark.parametrize("shift", [-1.4, -0.3, 0.0, 0.2, 2.0])
def test_finds_bass_entry_around_section_start(shift):
    assert find_hit(bass_from(20.0 + shift), DT, 20.0, BEAT) == pytest.approx(
        20.0 + shift, abs=0.02
    )


def test_unclear_step_returns_none():
    assert find_hit(bass_from(20.0, quiet=0.5), DT, 20.0, BEAT) is None


def test_ignores_step_far_from_section_start():
    assert find_hit(bass_from(30.0), DT, 20.0, BEAT) is None


def test_short_song_returns_none():
    assert find_hit(np.ones(10), DT, 0.02, BEAT) is None
