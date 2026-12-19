import numpy as np
import pytest

from src.eval import visual


def frames_from_luma(values, h=12, w=16):
    """フレームごとの輝度 (0〜1) から、画面全体がその明るさの RGB フレームを作る。"""
    v = (np.asarray(values, dtype=float) * 255).round().astype(np.uint8)
    return np.repeat(v[:, None, None, None], 3, axis=3) * np.ones((1, h, w, 1), dtype=np.uint8)


def test_luma_white_is_1_black_is_0():
    lum = visual.luma(frames_from_luma([0.0, 1.0]))
    assert lum[0].max() == pytest.approx(0.0)
    assert lum[1].min() == pytest.approx(1.0, abs=1e-3)


def test_frame_diff():
    d = visual.frame_diff(visual.luma(frames_from_luma([0.0, 0.5, 0.5])))
    assert d.tolist() == pytest.approx([0.0, 0.5, 0.0], abs=0.01)


def test_one_flash_is_a_pair_of_opposite_changes():
    lum = visual.luma(frames_from_luma([0, 0, 1, 1, 0, 0]))
    trans = visual.transitions(lum)
    assert trans.tolist() == [0, 0, 1, 0, -1, 0]
    assert visual.flash_frames(trans).sum() == 1


def test_gradual_change_in_same_direction_is_one_transition():
    lum = visual.luma(frames_from_luma([0, 0.15, 0.3, 0.45, 0.6]))
    assert np.abs(visual.transitions(lum)).sum() == 1


def test_small_changes_are_not_flashes():
    lum = visual.luma(frames_from_luma([0.5, 0.55, 0.5, 0.55, 0.5]))
    assert visual.flash_frames(visual.transitions(lum)).sum() == 0


def test_small_area_change_is_not_a_flash():
    frames = frames_from_luma([0, 1, 0, 1, 0])
    frames[:, :, 2:] = 0  # 明滅するのは左の 2/16 (12.5%) だけ。25% に届かない
    lum = visual.luma(frames)
    assert visual.flash_frames(visual.transitions(lum)).sum() == 0


@pytest.mark.parametrize("period, expected", [(10, 3.0), (6, 5.0), (30, 1.0)])
def test_flash_rate_max(period, expected):
    # period フレームごとに白黒が入れ替わる 30fps の映像 (2 回の入れ替わりで 1 回の点滅)
    n = 90
    values = [(i // (period // 2)) % 2 for i in range(n)]
    flashes = visual.flash_frames(visual.transitions(visual.luma(frames_from_luma(values))))
    assert visual.flash_rate_max(flashes, 30) == pytest.approx(expected, abs=1)


def test_moving_fine_pattern_is_not_a_flash():
    # 白黒の細かい縞が横に動くだけなら、ブロックの平均は変わらないので点滅ではない
    stripes = np.tile(np.array([0, 255] * 8, dtype=np.uint8), (12, 1))
    frames = np.stack([np.roll(stripes, k, axis=1) for k in range(10)])
    lum = visual.luma(np.repeat(frames[..., None], 3, axis=3))
    assert visual.flash_frames(visual.transitions(lum)).sum() == 0


def test_change_sign_takes_the_larger_direction():
    d = np.array([[0.2, 0.2, 0.2, -0.2]])
    assert visual.change_sign(d) == 1
    assert visual.change_sign(-d) == -1
    assert visual.change_sign(np.array([[0.2, 0.0, 0.0, 0.0, 0.0]])) == 0


def test_flash_rate_max_short_video_counts_all():
    assert visual.flash_rate_max(np.array([1, 0, 1], dtype=np.int8), 30) == 2.0


def test_flow_magnitude_detects_motion():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    base = (rng.random((40, 60)) > 0.5).astype(float)
    still = np.stack([base] * 4)
    moving = np.stack([np.roll(base, k * 2, axis=1) for k in range(4)])
    assert visual.flow_magnitude(moving)[1:].mean() > 5 * visual.flow_magnitude(still)[1:].mean()
