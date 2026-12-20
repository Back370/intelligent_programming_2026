import shutil
import subprocess

import pytest

from src.render.clips import clip_path, probe, read_frames

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg がない")


@pytest.fixture
def video(tmp_path):
    """横長 (64×32)、1 秒、30fps のテスト映像。"""
    path = tmp_path / "v.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x32:rate=30:duration=1",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_probe(video):
    info = probe(video)
    assert (info.width, info.height, info.fps, info.n_frames) == (64, 32, 30.0, 30)
    assert info.duration_sec == pytest.approx(1.0)


def test_read_frames_crops_to_target_aspect(video):
    frames = read_frames(video, 24, 18)  # 4:3 に切り抜いて縮小する
    assert frames.shape == (30, 18, 24, 3)
    assert frames.dtype.name == "uint8"


def test_read_frames_with_fps(video):
    assert len(read_frames(video, 16, 12, fps=10)) == 10


def test_clip_path(tmp_path):
    assert clip_path({"file": "clips/a.mp4"}, tmp_path) == tmp_path / "clips" / "a.mp4"
