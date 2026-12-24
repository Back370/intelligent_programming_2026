"""src/player/stream_video.py の、フレームを画面の大きさにする部分のテスト。

OpenCV は CI に入っていない (requirements-ci.txt) ので、ないときは飛ばす。
"""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from src.player.stream_video import H, W, encode, to_screen  # noqa: E402


def _frame(w, h):
    return np.full((h, w, 3), 200, dtype=np.uint8)


@pytest.mark.parametrize("fill", [False, True])
@pytest.mark.parametrize("size", [(640, 360), (360, 640), (320, 240), (100, 100)])
def test_to_screen_makes_320x240(size, fill):
    out = to_screen(_frame(*size), fill)
    assert out.shape == (H, W, 3)


def test_letterbox_adds_black_bars():
    # 16:9 を黒帯で収めると、上下の端は黒になる
    out = to_screen(_frame(640, 360), fill=False)
    assert out[0].max() == 0
    assert out[-1].max() == 0
    assert out[H // 2, W // 2].min() > 0


def test_fill_has_no_black_bars():
    out = to_screen(_frame(640, 360), fill=True)
    assert out.min() > 0


def test_encode_is_baseline_jpeg():
    # M5GO はプログレッシブ JPEG を描けないので、ベースライン (SOF0) であること
    data = encode(to_screen(_frame(640, 360), False), 50)
    assert data[:2] == b"\xff\xd8"
    assert b"\xff\xc0" in data
    assert b"\xff\xc2" not in data
