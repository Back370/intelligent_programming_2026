"""ルール評価のテスト動画と、それに合わせる曲 (src/eval/sample_videos.py) のテスト。"""

import numpy as np
import pytest

from src.eval import sample_videos as S
from src.extract.check import curves_errors

SHEET = {
    "global": {"fps": 30, "bpm": 120.0, "bar_sec": 2.0, "n_bars": 4},
    "sections": [
        {"id": "s0", "label": "break", "bars": [0, 1]},
        {"id": "s1", "label": "drop", "bars": [2, 3]},
    ],
}


def test_synth_curves_are_valid():
    curves = S.synth_curves(SHEET)
    assert curves_errors(curves) == []
    assert curves["n_frames"] == 240


def test_synth_curves_follow_beats_and_sections():
    curves = S.synth_curves(SHEET)
    beats = np.nonzero(curves["beats"])[0]
    assert beats.tolist() == list(range(0, 240, 15))  # 120 BPM = 15 フレームごと
    assert np.nonzero(curves["downbeats"])[0].tolist() == [0, 60, 120, 180]
    kick = np.asarray(curves["kick"])
    assert kick[:120].max() == 0  # break はキックなし
    assert kick[beats[beats >= 120]].min() == pytest.approx(1.0)
    rms = np.asarray(curves["rms"])
    assert rms[120:].mean() > rms[:120].mean()


def test_make_video_shapes_and_late_shift():
    pytest.importorskip("cv2")
    curves = S.synth_curves(SHEET)
    for kind in S.KINDS:
        video = S.make_video(kind, curves, SHEET)
        assert video.shape == (240, 120, 160, 3) and video.dtype == np.uint8
    good = S.make_video("good", curves, SHEET)
    late = S.make_video("late", curves, SHEET)
    assert np.array_equal(late[S.LATE_FRAMES :], good[: -S.LATE_FRAMES])


def test_make_video_rejects_unknown_kind():
    with pytest.raises(ValueError):
        S.make_video("noisy", S.synth_curves(SHEET), SHEET)
