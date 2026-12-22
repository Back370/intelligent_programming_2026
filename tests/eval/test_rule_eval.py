"""ルール評価 (EVL-01) のテスト。

映像を測る部分 (cv2) を使わないテストは CI で動かす。テスト動画 5 本の判定 (docs/testing.md §3) は
cv2 で映像を作って測るので slow にする。
"""

import json
from pathlib import Path

import numpy as np
import pytest

from src.eval import rule_eval as R
from src.eval import sample_videos as S
from src.extract.check import schema_errors

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture(scope="module")
def envelope():
    return json.loads((EXAMPLES / "cue_envelope_example.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def curves(envelope):
    return S.synth_curves(envelope["cue_sheet"], envelope["song_id"])


# ── 小さな計算 ──────────────────────────────────────────────


def test_spearman():
    x = np.arange(10.0)
    assert R.spearman(x, x**2) == pytest.approx(1.0)
    assert R.spearman(x, -x) == pytest.approx(-1.0)
    assert R.spearman(x, np.ones(10)) == 0.0


def test_match_rate_counts_events_within_one_frame():
    targets = np.array([0, 15, 30])
    assert R.match_rate(np.array([1, 14, 22]), targets) == pytest.approx(2 / 3)
    assert R.match_rate(np.array([], dtype=int), targets) == 0.0
    assert R.match_rate(np.array([5]), np.array([], dtype=int)) == 0.0


def test_peaks_finds_local_maxima_above_threshold():
    x = np.zeros(40)
    x[[5, 20, 35]] = [1.0, 0.8, 0.1]
    assert R.peaks(x).tolist() == [5, 20]


def test_lag_factor():
    assert R.lag_factor(0) == 1.0
    assert R.lag_factor(1000 / 30) == 1.0  # 1 フレームまでは減点しない
    assert R.lag_factor(-133.3) < 0.2
    assert R.lag_factor(150) == 0.0


def test_best_lag_finds_delay_and_ignores_unrelated_video():
    rng = np.random.default_rng(0)
    kick = np.zeros(300)
    kick[::15] = 1.0
    mask = np.ones(300, dtype=bool)
    assert R.best_lag(np.roll(kick, 4), kick, mask) == 4
    assert R.best_lag(np.roll(kick, -2), kick, mask) == -2
    assert R.best_lag(rng.random(300) * 0.01, kick, mask) == 0  # 反応していなければ 0


def test_make_bars_handles_bar_after_song_end():
    # n_bars は (曲の長さ − bar_offset) / bar_sec の切り上げなので、最後の小節が曲の終わりの
    # 直前から始まることがある。空の小節でもエネルギーが nan にならない
    sheet = {"global": {"bpm": 120.0, "bar_sec": 2.0, "n_bars": 3}}
    curves = {"n_frames": 121, "bar_offset_sec": 0.5}
    for key in ("rms", "low", "kick"):
        curves[key] = list(np.linspace(0, 1, 121))
    bars = R.make_bars(curves, sheet)
    assert bars.starts == [0, 75, 121, 121]
    assert not np.isnan(bars.energy).any()
    assert len(bars) == 3


def test_detect_cuts_needs_both_structure_and_color_change():
    n = 40
    hist = np.zeros((n, 32))
    hist[:20, 0] = 1
    hist[20:, 5] = 1
    struct = np.full(n, 0.1)
    struct[20] = 0.5
    assert np.nonzero(R.detect_cuts(struct, hist))[0].tolist() == [20]
    # 動きの速い素材: 構造は毎フレーム大きく変わるが、色は同じ → 切替ではない
    assert R.detect_cuts(np.full(n, 0.5), np.tile(hist[:1], (n, 1))).sum() == 0
    # 明るさだけが変わる (色のヒストグラムは変わるが、構造は変わらない) → 切替ではない
    assert R.detect_cuts(np.full(n, 0.1), hist).sum() == 0


def test_cue_switch_frames_skips_same_clip(envelope):
    sheet = json.loads(json.dumps(envelope["cue_sheet"]))
    cues = [c for sec in sheet["sections"] for c in sec["cues"]]
    cues[1]["clip"] = cues[0]["clip"]  # 2 つ目の cue が同じ素材を続ける
    bars = R.Bars(starts=[b * 56 for b in range(sheet["global"]["n_bars"] + 1)], energy=np.zeros(1))
    frames = [f for f, _ in R.cue_switch_frames(sheet, bars)]
    assert bars.starts[cues[1]["bar"]] not in frames
    assert frames[0] == bars.starts[cues[2]["bar"]]
    assert 0 not in frames


# ── 採点 (映像の特徴を手で作る) ──────────────────────────────


def features_following_music(curves, sheet, *, flashes=None) -> R.VideoFeatures:
    """曲のエネルギーとキックに合わせて動く映像の特徴を、映像を作らずに直接作る。"""
    n = curves["n_frames"]
    kick = np.asarray(curves["kick"])
    energy = np.asarray(curves["rms"])
    bright = 0.2 + 0.3 * energy + 0.2 * kick
    section = np.zeros(n, dtype=int)
    bars = R.make_bars(curves, sheet)
    for k, sec in enumerate(sheet["sections"]):
        section[bars.starts[sec["bars"][0]] :] = k
    hist = np.zeros((n, 32), dtype=np.float32)
    hist[np.arange(n), (section * 5) % 32] = 1
    return R.VideoFeatures(
        bright=bright,
        change=np.abs(np.diff(bright, prepend=bright[:1])) + 0.04 * energy,
        motion=0.018 * energy,
        cuts=np.zeros(n, dtype=np.int8),
        hist=hist,
        flashes=np.zeros(n, dtype=np.int8) if flashes is None else flashes,
    )


def test_video_following_music_passes(curves, envelope):
    video = features_following_music(curves, envelope["cue_sheet"])
    score = R.evaluate(video, curves, envelope, [])
    assert schema_errors(score, "score.schema.json") == []
    assert score["hard_ok"] and score["pass"], score["metrics"]
    assert score["metrics"]["lag_ms"] == 0
    assert len(score["timeline"]) == envelope["cue_sheet"]["global"]["n_bars"]
    assert [s["id"] for s in score["sections"]] == [
        s["id"] for s in envelope["cue_sheet"]["sections"]
    ]


def test_flashing_fails_gate(curves, envelope):
    flashes = np.zeros(curves["n_frames"], dtype=np.int8)
    flashes[::8] = 1  # 1 秒 3.75 回
    video = features_following_music(curves, envelope["cue_sheet"], flashes=flashes)
    score = R.evaluate(video, curves, envelope, [])
    assert not score["hard_ok"] and not score["pass"]
    assert score["metrics"]["flash_rate_max"] > 3
    assert any(i["metric"] == "flash_rate_max" for i in score["issues"])


def test_structure_error_fails_gate(curves, envelope):
    video = features_following_music(curves, envelope["cue_sheet"])
    score = R.evaluate(video, curves, envelope, ["s2: 切替の間隔が 2 小節未満"])
    assert not score["hard_ok"] and not score["pass"]
    assert any(i["metric"] == "structure" for i in score["issues"])


def test_too_many_cuts_lowers_calm(curves, envelope):
    video = features_following_music(curves, envelope["cue_sheet"])
    video.cuts[::14] = 1  # 1 拍ごとに切替 (1 小節 4 回)
    score = R.evaluate(video, curves, envelope, [])
    assert score["metrics"]["calm"] < 0.7
    assert any(i["metric"] == "calm" for i in score["issues"])


# ── テスト動画 5 本 (docs/testing.md §3) ─────────────────────


def jpeg_roundtrip(video: np.ndarray) -> np.ndarray:
    """M5GO に送るのと同じ 320×240・画質 70 の JPEG を通して、160×120 に戻す。"""
    import cv2

    from src.render.render import encode_jpeg

    out = []
    for f in video:
        big = cv2.resize(f, (320, 240), interpolation=cv2.INTER_LINEAR)
        data = np.frombuffer(encode_jpeg(big, 70), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1]
        out.append(cv2.resize(img, (160, 120), interpolation=cv2.INTER_AREA))
    return np.stack(out)


@pytest.mark.slow
@pytest.mark.parametrize("jpeg", [False, True], ids=["raw", "jpeg"])
@pytest.mark.parametrize("kind", S.KINDS)
def test_sample_video_verdicts(kind, jpeg, curves, envelope):
    pytest.importorskip("cv2")
    video = S.make_video(kind, curves, envelope["cue_sheet"])
    if jpeg:
        video = jpeg_roundtrip(video)
    score = R.evaluate(R.measure_video(video), curves, envelope, [])
    assert schema_errors(score, "score.schema.json") == []
    m = score["metrics"]
    notes = " / ".join(i["note"] for i in score["issues"])
    if kind == "good":
        assert score["pass"], (m, notes)
        assert m["lag_ms"] == 0
        return
    assert not score["pass"], m
    if kind == "late":
        assert m["sync"] < 0.4
        assert m["lag_ms"] == pytest.approx(1000 / 30 * S.LATE_FRAMES, abs=0.01)
        assert "遅れています" in notes
    elif kind == "offbeat":
        assert m["sync"] < 0.4
        assert "裏拍" in notes
    elif kind == "static":
        assert m["arc"] < 0.4 and m["sync"] < 0.4
    elif kind == "flashing":
        assert not score["hard_ok"]
        assert m["flash_rate_max"] > 3
        assert m["calm"] < 1.0 and "切り替えが多すぎる" in notes


@pytest.mark.slow
def test_score_run_reads_frames_and_writes_score(tmp_path, curves, envelope):
    pytest.importorskip("cv2")
    import cv2

    from src.render.render import encode_jpeg

    video = S.make_video("good", curves, envelope["cue_sheet"])
    run = tmp_path / envelope["run_id"]
    (run / "frames").mkdir(parents=True)
    entries = []
    for i, f in enumerate(video):
        name = f"frames/{i:06d}.jpg"
        data = encode_jpeg(cv2.resize(f, (320, 240)), 70)
        (run / name).write_bytes(data)
        entries.append({"i": i, "t_sec": round(i / 30, 3), "file": name, "bytes": len(data)})
    frames_doc = {
        "schema_version": "frame-1",
        "song_id": envelope["song_id"],
        "run_id": envelope["run_id"],
        "fps": 30,
        "width": 320,
        "height": 240,
        "jpeg_quality": 70,
        "frames": entries,
    }
    (run / "frames.json").write_text(json.dumps(frames_doc), encoding="utf-8")
    (run / "cue.json").write_text(json.dumps(envelope), encoding="utf-8")
    curves_path = tmp_path / "curves.json"
    curves_path.write_text(json.dumps(curves), encoding="utf-8")

    path = R.score_run(run, curves_path)
    score = json.loads(path.read_text(encoding="utf-8"))
    assert path == run / "score.json"
    assert schema_errors(score, "score.schema.json") == []
    assert score["pass"] and score["hard_ok"]


def test_cue_switch_frames_follow_moved_starts(envelope):
    sheet = envelope["cue_sheet"]
    cues = [cue for sec in sheet["sections"] for cue in sec["cues"]]
    starts = [100 * k for k in range(len(cues))]
    expected = [100 * k for k in range(1, len(cues)) if cues[k]["clip"] != cues[k - 1]["clip"]]
    assert [f for f, _ in R.cue_switch_frames(sheet, None, starts)] == expected
