import numpy as np
import pytest

from src.eval import visual
from src.render import compose

BLACK = np.zeros((16, 8, 3), dtype=np.uint8)
WHITE = np.full((16, 8, 3), 255, dtype=np.uint8)


def test_crossfade_ends_and_middle():
    assert (compose.crossfade(BLACK, WHITE, 0.0) == 0).all()
    assert (compose.crossfade(BLACK, WHITE, 1.0) == 255).all()
    assert compose.crossfade(BLACK, WHITE, 0.5).mean() == pytest.approx(127.5, abs=1)


def test_wipe_left_to_right():
    out = compose.wipe(BLACK, WHITE, 0.5)
    assert (out[:, :4] == 255).all() and (out[:, 4:] == 0).all()


def test_glitch_is_reproducible():
    a = compose.glitch(BLACK, WHITE, 0.5, seed=3, frame=10)
    b = compose.glitch(BLACK, WHITE, 0.5, seed=3, frame=10)
    assert (a == b).all()


def test_glitch_goes_from_prev_to_next():
    assert (compose.glitch(BLACK, WHITE, 0.0, seed=1, frame=0) == 0).all()
    assert (compose.glitch(BLACK, WHITE, 1.0, seed=1, frame=0) == 255).all()


def test_glitch_does_not_flash():
    # 帯は一度だけ次の素材に変わるので、黒→白の切替でも点滅 (明暗の往復) にならない
    big_black, big_white = np.zeros((120, 160, 3), np.uint8), np.full((120, 160, 3), 255, np.uint8)
    frames = np.stack(
        [compose.glitch(big_black, big_white, (k + 1) / 15, seed=7, frame=k) for k in range(14)]
    )
    flashes = visual.flash_frames(visual.transitions(visual.luma(frames)))
    assert flashes.sum() == 0


def test_blend_rejects_unknown_kind():
    with pytest.raises(ValueError):
        compose.blend("none", BLACK, WHITE, 0.5)
