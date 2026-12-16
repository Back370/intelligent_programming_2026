import hashlib
import re
from datetime import datetime

import pytest

from src import pipeline


def test_song_id_is_first_12_chars_of_sha1(tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"dummy audio bytes")

    song_id = pipeline.make_song_id(audio)

    assert song_id == hashlib.sha1(b"dummy audio bytes").hexdigest()[:12]


def test_run_id_format():
    run_id = pipeline.make_run_id(datetime(2026, 12, 14, 15, 30, 12))

    assert re.fullmatch(r"20261214-153012-[0-9a-f]{4}", run_id)


def test_run_rejects_unknown_planner(tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"x")

    with pytest.raises(ValueError):
        pipeline.run(audio, planner="llm", data_dir=tmp_path / "data")
