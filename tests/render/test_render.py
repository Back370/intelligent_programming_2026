import copy
import json
import shutil
import subprocess

import numpy as np
import pytest

from src.render import render as rd

BPM = 120.0  # 1 拍 = 15 フレーム、1 小節 = 60 フレーム


def make_cue(bar, clip, transition="none", beats=0, speed=1, n_bars=2):
    return {
        "bar": bar,
        "n_bars": n_bars,
        "clip": clip,
        "speed": speed,
        "effect_preset": "plain",
        "effects": [],
        "transition": {"type": transition, "beats": beats},
    }


def make_sheet(cues, n_bars=8):
    return {
        "version": "1.0",
        "concept": "test",
        "global": {"fps": 30, "bpm": BPM, "bar_sec": 2.0, "n_bars": n_bars},
        "sections": [
            {
                "id": "s0",
                "label": "drop",
                "bars": [0, n_bars - 1],
                "intent": "drop：最大エネルギー",
                "candidates": sorted({c["clip"] for c in cues}),
                "cues": cues,
            }
        ],
    }


class FakeLibrary(rd.ClipLibrary):
    """素材を読まずに、フレームの値 = 素材ごとの基準値 + 素材の中の番号 にする偽の素材。"""

    BASE = {"a": 0, "b": 100}

    def __init__(self, n=60, native_bpm=120):
        self.clips = {k: {"id": k, "native_bpm": native_bpm} for k in self.BASE}
        self.n = n

    def frames(self, clip_id):
        idx = np.arange(self.n) + self.BASE[clip_id]
        return np.repeat(idx.astype(np.uint8)[:, None, None, None], 3, axis=3) * np.ones(
            (1, 2, 2, 1), dtype=np.uint8
        )

    def step(self, clip_id, speed, bpm):
        return speed * bpm / self.clips[clip_id]["native_bpm"]


def render_values(sheet, n_frames=480, offset=0.0):
    timing = rd.Timing(n_frames, BPM, 2.0, offset)
    return [int(f[0, 0, 0]) for f in rd.iter_frames(sheet, timing, FakeLibrary())]


def test_bar_frame_uses_offset_and_bar_0_starts_at_song_head():
    t = rd.Timing(600, BPM, 2.0, 0.5)
    assert [t.bar_frame(b) for b in (0, 1, 2)] == [0, 75, 135]


def test_segments_cover_the_song():
    sheet = make_sheet([make_cue(0, "a", n_bars=4), make_cue(4, "b", "crossfade", 2, n_bars=4)])
    segs = rd.segments(sheet, rd.Timing(480, BPM, 2.0, 0.0))
    assert [(s.start, s.end, s.changes_clip, s.transition_frames) for s in segs] == [
        (0, 240, True, 0),
        (240, 480, True, 30),  # 2 拍 = 30 フレーム
    ]


def test_frame_count_is_n_frames():
    sheet = make_sheet([make_cue(0, "a", n_bars=8)])
    assert len(render_values(sheet, n_frames=455)) == 455


def test_clip_loops_from_its_head():
    sheet = make_sheet([make_cue(0, "a", n_bars=8)])
    values = render_values(sheet)
    assert values[:3] == [0, 1, 2]
    assert values[60:62] == [0, 1]  # 60 フレームの素材は頭に戻る


def test_same_clip_continues_without_restarting():
    sheet = make_sheet([make_cue(0, "a", n_bars=2), make_cue(2, "a", n_bars=6)])
    values = render_values(sheet)
    assert values[119:122] == [59, 0, 1]  # 小節 2 (120 フレーム) で頭に戻されない (ループの続き)
    assert values[100] == 40


def test_speed_and_native_bpm_change_playback_rate():
    sheet = make_sheet([make_cue(0, "a", speed=0.5, n_bars=8)])
    assert render_values(sheet)[:6] == [0, 0, 1, 1, 2, 2]


def test_cut_switches_at_bar_head():
    sheet = make_sheet([make_cue(0, "a", n_bars=4), make_cue(4, "b", "cut", 0, n_bars=4)])
    values = render_values(sheet)
    assert values[239] == 59 and values[240] == 100  # b は頭から再生する


def test_crossfade_mixes_previous_clip_for_two_beats():
    sheet = make_sheet([make_cue(0, "a", n_bars=4), make_cue(4, "b", "crossfade", 2, n_bars=4)])
    values = render_values(sheet)
    assert 0 < values[240] < 100  # 混ざり始め (a 寄り)
    assert values[254] == pytest.approx((0 + 14) * 0.5 + (100 + 14) * 0.5, abs=2)  # 真ん中
    assert values[270] == 130  # 2 拍のあとは b だけ


def test_offset_shifts_cue_start():
    sheet = make_sheet([make_cue(0, "a", n_bars=4), make_cue(4, "b", "cut", 0, n_bars=4)])
    values = render_values(sheet, offset=0.5)
    assert values[254] < 100 and values[255] == 100  # (0.5 + 4 × 2) × 30 = 255


def test_effect_fn_is_applied_per_frame():
    sheet = make_sheet([make_cue(0, "a", n_bars=8)])
    timing = rd.Timing(10, BPM, 2.0, 0.0)
    seen = []

    def effect(frame, cue, i):
        seen.append((cue["clip"], i))
        return frame

    list(rd.iter_frames(sheet, timing, FakeLibrary(), effect))
    assert seen[:2] == [("a", 0), ("a", 1)] and len(seen) == 10


# ── 本物の mp4 から JPEG を書く (ffmpeg が要る) ──────────────────────


@pytest.fixture
def song(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg がない")
    dataset = tmp_path / "dataset"
    (dataset / "clips").mkdir(parents=True)
    for name, color in (("red_01", "red"), ("blue_01", "blue")):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=64x36:r=30:d=2",
                "-pix_fmt",
                "yuv420p",
                str(dataset / "clips" / f"{name}.mp4"),
            ],
            check=True,
        )
    base = json.loads(open("examples/clip_catalog_example.json", encoding="utf-8").read())["clips"][
        0
    ]
    catalog = {
        "catalog_version": "cat-v1",
        "clips": [
            dict(base, id=n, file=f"clips/{n}.mp4", native_bpm=120) for n in ("red_01", "blue_01")
        ],
    }
    (tmp_path / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    curves = json.loads(open("examples/curves_example.json", encoding="utf-8").read())
    curves = copy.deepcopy(curves)
    song_id = curves["song_id"]
    sheet = make_sheet([make_cue(0, "red_01", n_bars=1)], n_bars=1)  # 2 秒の曲は 1 小節
    run = tmp_path / "data" / song_id / "20261220-120000-abcd"
    run.mkdir(parents=True)
    envelope = {
        "schema_version": "cue-envelope-2",
        "song_id": song_id,
        "run_id": run.name,
        "planner": "rule",
        "policy": {"algo": "rule", "version": "rule-v1", "checkpoint": None},
        "catalog_version": "cat-v1",
        "cue_sheet": sheet,
    }
    (run / "cue.json").write_text(json.dumps(envelope), encoding="utf-8")
    (run.parent / "curves.json").write_text(json.dumps(curves), encoding="utf-8")
    return run, dataset, tmp_path / "catalog.json", curves


def test_render_writes_jpeg_frames_and_listing(song):
    run, dataset, catalog, curves = song
    path = rd.render(
        run / "cue.json",
        run.parent / "curves.json",
        catalog_path=catalog,
        dataset_dir=dataset,
        width=32,
        height=24,
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert rd.frames_errors(doc, run) == []
    assert len(doc["frames"]) == curves["n_frames"]
    assert (doc["width"], doc["height"], doc["jpeg_quality"]) == (32, 24, 70)
    import cv2

    img = cv2.imread(str(run / doc["frames"][10]["file"]))
    assert img.shape == (24, 32, 3)
    assert img[:, :, 2].mean() > 200 and img[:, :, 0].mean() < 60  # 赤 (BGR)


def test_render_removes_stale_frames(song):
    run, dataset, catalog, _ = song
    (run / "frames").mkdir()
    (run / "frames" / "999999.jpg").write_bytes(b"old")
    rd.render(
        run / "cue.json",
        run.parent / "curves.json",
        catalog_path=catalog,
        dataset_dir=dataset,
        width=32,
        height=24,
    )
    assert not (run / "frames" / "999999.jpg").exists()


def test_render_rejects_other_song(song):
    run, dataset, catalog, curves = song
    curves["song_id"] = "ffffffffffff"
    (run.parent / "curves.json").write_text(json.dumps(curves), encoding="utf-8")
    with pytest.raises(ValueError, match="曲が違う"):
        rd.render(
            run / "cue.json",
            run.parent / "curves.json",
            catalog_path=catalog,
            dataset_dir=dataset,
            width=32,
            height=24,
        )


def test_frames_errors_catch_wrong_bytes(song):
    run, dataset, catalog, _ = song
    path = rd.render(
        run / "cue.json",
        run.parent / "curves.json",
        catalog_path=catalog,
        dataset_dir=dataset,
        width=32,
        height=24,
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["frames"][3]["bytes"] += 1
    assert any("bytes" in e for e in rd.frames_errors(doc, run))


def test_render_trace_has_one_line_per_frame(song, tmp_path):
    from src import trace

    run, dataset, catalog, curves = song
    with trace.recording(tmp_path / "trace"), trace.stage("render"):
        rd.render(
            run / "cue.json",
            run.parent / "curves.json",
            catalog_path=catalog,
            dataset_dir=dataset,
            width=32,
            height=24,
        )

    lines = (tmp_path / "trace" / "render.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    frames = [e for e in events if e["event"] == "frame"]
    assert [f["i"] for f in frames] == list(range(curves["n_frames"]))
    assert frames[0]["clip"] == "red_01" and "applied" in frames[0] and "guard" in frames[0]
    assert [e["event"] for e in events if e["event"] != "frame"] == [
        "start",
        "clip_loaded",
        "segment",
        "done",
    ]


def test_drop_hits_move_only_that_cue():
    cues = [make_cue(0, "a"), make_cue(2, "b", "cut"), make_cue(4, "c", "cut")]
    grid = rd.Timing(480, BPM, 2.0, 0.0)
    moved = rd.Timing(480, BPM, 2.0, 0.0, {2: 3.0})
    assert [s.start for s in rd.segments(make_sheet(cues), grid)] == [0, 120, 240]
    out = rd.segments(make_sheet(cues), moved)
    assert [(s.start, s.end) for s in out] == [(0, 90), (90, 240), (240, 480)]
    assert moved.bar_frame(2) == 120  # 小節の時刻は変わらない


def test_drop_hit_past_neighbour_is_ignored():
    cues = [make_cue(0, "a"), make_cue(2, "b", "cut"), make_cue(4, "c", "cut")]
    late = rd.Timing(480, BPM, 2.0, 0.0, {2: 9.0})
    assert [s.start for s in rd.segments(make_sheet(cues), late)] == [0, 120, 240]


def test_hits_of_reads_old_curves():
    assert rd.hits_of({"schema_version": "curves-1"}) == {}
    assert rd.hits_of({"drop_hits": [{"bar": 3, "sec": 5.5}]}) == {3: 5.5}
