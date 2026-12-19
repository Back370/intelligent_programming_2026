"""合成曲 (答えが分かっている曲) を実際に解析する。librosa が要り、数秒かかる。"""

import json
import math

import pytest

pytest.importorskip("librosa")

from src.extract.check import brief_errors, curves_errors, song_errors  # noqa: E402
from src.extract.extract_params import extract  # noqa: E402
from src.extract.synth_song import make_song, write_wav  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module", params=[(128.0, 0.25), (140.0, 0.0), (100.0, 1.1)])
def analyzed(request, tmp_path_factory):
    bpm, first_downbeat = request.param
    song = make_song(bpm, first_downbeat_sec=first_downbeat)
    tmp = tmp_path_factory.mktemp("song")
    brief_path, curves_path = extract(write_wav(song, tmp / "song.wav"), data_dir=tmp / "data")
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    curves = json.loads(curves_path.read_text(encoding="utf-8"))
    return song, brief, curves, brief_path


def test_outputs_pass_checks(analyzed):
    _, brief, curves, _ = analyzed
    assert brief_errors(brief) + curves_errors(curves) + song_errors(brief, curves) == []


def test_written_under_song_id(analyzed):
    _, brief, _, brief_path = analyzed
    assert brief_path.parent.name == brief["song_id"]


def test_bpm(analyzed):
    song, brief, _, _ = analyzed
    assert brief["bpm"] == pytest.approx(song.bpm, abs=0.1)


def test_bar_offset_within_one_frame(analyzed):
    song, _, curves, _ = analyzed
    expected = song.first_downbeat_sec % song.bar_sec
    assert curves["bar_offset_sec"] == pytest.approx(expected, abs=1 / 30)


def test_downbeats_on_bar_heads(analyzed):
    song, _, curves, _ = analyzed
    frames = [i for i, v in enumerate(curves["downbeats"]) if v]
    expected = [round(t * 30) for t in song.downbeats_sec]
    assert len(frames) >= len(expected)
    hits = sum(any(abs(f - e) <= 1 for f in frames) for e in expected)
    assert hits == len(expected)


def test_sections_match_layout(analyzed):
    song, brief, curves, _ = analyzed
    # 合成曲の小節番号は最初の小節の頭が 0。弱起が 1 小節に満たないので番号はそのまま使える
    truth = song.section_bars()
    got = [(s["label"], s["bars"][0]) for s in brief["sections"]]
    assert [label for label, _ in got] == [label for label, _, _ in truth]
    for (_, start), (_, t_start, _) in zip(got, truth, strict=True):
        assert abs(start - t_start) <= 1


def test_kick_peaks_on_beats_in_drop(analyzed):
    song, brief, curves, _ = analyzed
    drop = next(s for s in brief["sections"] if s["label"] == "drop")
    i0, i1 = math.ceil(drop["start_sec"] * 30), int(drop["end_sec"] * 30)
    beats = [i for i in range(i0, i1) if curves["beats"][i]]
    off = [i + 7 for i in beats if i + 7 < i1]  # 拍と拍の間 (128 BPM で 1 拍 = 14 フレーム)
    on_mean = sum(curves["kick"][i] for i in beats) / len(beats)
    off_mean = sum(curves["kick"][i] for i in off) / len(off)
    assert on_mean > off_mean + 0.3
