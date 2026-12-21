"""軽量版ルール評価 (EVL-02) のテスト。映像を作らないので CI で動かす。"""

import copy
import json
import time
from pathlib import Path

import numpy as np
import pytest

from src.eval import sample_videos as S
from src.eval.clip_profiles import MAX_JUMP
from src.eval.rule_eval_lite import FPS, STAGE_MOTION, LiteEvaluator
from src.extract.check import schema_errors

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture(scope="module")
def envelope():
    return json.loads((EXAMPLES / "cue_envelope_example.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def catalog():
    return json.loads((EXAMPLES / "clip_catalog_example.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def lite(envelope, catalog):
    curves = S.synth_curves(envelope["cue_sheet"], envelope["song_id"])
    return LiteEvaluator(curves, catalog)


def one_clip_sheet(sheet, clip, speed=1, preset_effects=(), preset="plain"):
    """すべての cue を同じ素材・速さ・加工にしたキューシート。"""
    out = copy.deepcopy(sheet)
    for sec in out["sections"]:
        for cue in sec["cues"]:
            cue.update(clip=clip, speed=speed, effect_preset=preset, effects=list(preset_effects))
            cue["transition"] = {"type": "none", "beats": 0}
    return out


def test_score_matches_schema_and_is_fast(lite, envelope):
    lite(envelope)  # 1 回目は numpy の準備が入るので測らない
    t = time.perf_counter()
    score = lite(envelope)
    elapsed = time.perf_counter() - t
    assert schema_errors(score, "score.schema.json") == []
    assert score["song_id"] == envelope["song_id"]
    assert elapsed < 0.1  # 92 秒の曲。手元では約 15ms


def test_accepts_bare_cue_sheet(lite, envelope):
    a = lite(envelope)
    b = lite(envelope["cue_sheet"])
    assert a["total"] == b["total"]
    assert lite.total(envelope["cue_sheet"]) == a["total"]


def test_deterministic(lite, envelope):
    f1 = lite.features(envelope["cue_sheet"])
    f2 = lite.features(envelope["cue_sheet"])
    assert np.array_equal(f1.change, f2.change)


def test_plain_clip_keeps_catalog_brightness_and_motion_scales_with_speed(lite, envelope, catalog):
    sheet = envelope["cue_sheet"]
    clip = catalog["clips"][0]
    slow = lite.features(one_clip_sheet(sheet, clip["id"], speed=1))
    fast = lite.features(one_clip_sheet(sheet, clip["id"], speed=2))
    assert np.allclose(slow.bright, clip["brightness"])
    assert np.allclose(fast.motion, 2 * slow.motion)
    assert slow.flashes.sum() == 0


def test_kick_brightness_lights_up_on_kicks(lite, envelope):
    sheet = one_clip_sheet(
        envelope["cue_sheet"],
        "laser_sweep_01",
        preset="kick_pulse",
        preset_effects=[{"type": "brightness", "driver": "kick", "amount": 0.4}],
    )
    video = lite.features(sheet)
    kick = np.asarray(lite.curves["kick"])
    assert np.corrcoef(video.bright, kick)[0, 1] > 0.9


def test_reacting_to_kicks_raises_sync(lite, envelope):
    plain = one_clip_sheet(envelope["cue_sheet"], "laser_sweep_01")
    pulse = one_clip_sheet(
        envelope["cue_sheet"],
        "laser_sweep_01",
        preset="kick_pulse",
        preset_effects=[{"type": "brightness", "driver": "kick", "amount": 0.4}],
    )
    assert lite(pulse)["metrics"]["sync"] > lite(plain)["metrics"]["sync"] + 0.3


def test_strobe_flashes_are_capped_like_the_render_guard(lite, envelope):
    sheet = one_clip_sheet(
        envelope["cue_sheet"],
        "particles_drift_01",  # 暗い素材 (明るい素材では白に近づけても点滅にならない)
        preset="kick_strobe",
        preset_effects=[{"type": "strobe", "driver": "kick", "amount": 0.6}],
    )
    video = lite.features(sheet)
    assert video.flashes.sum() > 0
    window = np.convolve(video.flashes, np.ones(FPS, dtype=int))
    assert window.max() <= 2


def test_step_effects_change_only_on_beats(lite, envelope):
    """split・mirror などの段階は、レンダラと同じく拍の頭でだけ切り替わる。"""
    plain = lite.features(one_clip_sheet(envelope["cue_sheet"], "laser_sweep_01"))
    effects = [{"type": "split", "driver": "bar_phase", "amount": 1.0}]
    sheet = one_clip_sheet(envelope["cue_sheet"], "laser_sweep_01", preset_effects=effects)
    video = lite.features(sheet)
    added = np.flatnonzero(video.change - plain.change > 0.1)
    heads = set(np.flatnonzero(np.asarray(lite.curves["beats"]) > 0.5))
    assert len(added) > 0
    assert set(added) <= heads


def test_invert_flips_brightness(lite, envelope):
    plain = lite.features(one_clip_sheet(envelope["cue_sheet"], "particles_drift_01"))
    effects = [{"type": "invert", "driver": "const", "amount": 1.0}]
    sheet = one_clip_sheet(envelope["cue_sheet"], "particles_drift_01", preset_effects=effects)
    video = lite.features(sheet)
    assert np.allclose(video.bright, 1 - plain.bright)


def test_cut_and_glitch_add_change(lite, envelope):
    sheet = envelope["cue_sheet"]
    video = lite.features(sheet)
    bar_sec = sheet["global"]["bar_sec"]
    cut_frame = int(round(16 * bar_sec * FPS))  # 小節 16: cut で laser_sweep_01 に変わる
    assert video.change[cut_frame] >= 0.2
    glitch_frame = int(round(20 * bar_sec * FPS))  # 小節 20: glitch で strobe_hit_01 に変わる
    beat = int(round(60 / sheet["global"]["bpm"] * FPS))
    assert video.change[glitch_frame : glitch_frame + beat].min() >= 0.09


def test_energy_matched_plan_beats_reversed_plan(lite, envelope, catalog):
    """曲が盛り上がるところで動きの大きい素材を使う案のほうが、逆の案より点が高い。"""
    sheet = envelope["cue_sheet"]
    by_motion = sorted(catalog["clips"], key=lambda c: c["motion"])
    calm, busy = by_motion[0]["id"], by_motion[-2]["id"]
    loud = {"build", "drop"}

    def plan(loud_clip, quiet_clip):
        out = copy.deepcopy(sheet)
        for sec in out["sections"]:
            for cue in sec["cues"]:
                cue["clip"] = loud_clip if sec["label"] in loud else quiet_clip
                cue["speed"] = 1
                cue["effect_preset"] = "kick_pulse"
                cue["effects"] = [{"type": "brightness", "driver": "kick", "amount": 0.4}]
        return out

    good = lite(plan(busy, calm))
    bad = lite(plan(calm, busy))
    assert good["metrics"]["arc"] > bad["metrics"]["arc"]
    assert good["total"] > bad["total"]


def test_agreement_stats():
    from src.eval.compare_lite import agreement

    def score(total, passed, **m):
        metrics = dict.fromkeys(("sync", "arc", "variety", "calm", "exposure"), 0.5) | m
        return {"total": total, "pass": passed, "metrics": metrics}

    pairs = [
        (score(0.5, False, arc=0.1), score(0.55, False, arc=0.3)),
        (score(0.6, False, arc=0.2), score(0.66, True, arc=0.4)),
        (score(0.8, True, arc=0.9), score(0.85, True, arc=0.95)),
    ]
    out = agreement(pairs)
    assert out["n"] == 3
    assert out["total"]["pearson"] > 0.99 and out["total"]["spearman"] == 1.0
    assert out["total"]["mean_diff"] == pytest.approx(0.053, abs=1e-3)
    assert out["sync"]["pearson"] is None  # どちらも一定なら相関は出さない
    assert out["pass_agree"] == pytest.approx(2 / 3, abs=1e-3)


def ramp_profile(n=60, step_fps=None):
    """明るさが 0 から少しずつ上がる素材の表 (clip_profiles と同じ形)。"""
    return {
        "bright": (np.arange(n) / n).astype(np.float32),
        "motion": np.tile(0.001 * np.arange(1, MAX_JUMP + 1)[:, None], (1, n)).astype(np.float32),
        "change": np.tile(0.01 * np.arange(1, MAX_JUMP + 1)[:, None], (1, n)).astype(np.float32),
        "hist": np.eye(32, dtype=np.float32)[5],
        "fps": np.float32(step_fps),
    }


def test_profiled_clip_follows_frames_like_the_renderer(envelope, catalog):
    """表のある素材は、レンダラと同じく頭から 1 フレームずつ進み、最後まで来たら頭に戻る。"""
    sheet = envelope["cue_sheet"]
    clip = catalog["clips"][0]
    bpm = sheet["global"]["bpm"]
    # 等速で出力 1 フレームに素材 1 フレーム進むように fps を決める (切り捨てで 0.999… に
    # ならないよう、わずかに速くする。レンダラも int(pos) で切り捨てる)
    prof = ramp_profile(step_fps=FPS * clip["native_bpm"] / bpm * 1.0001)
    curves = S.synth_curves(sheet, envelope["song_id"])
    lite = LiteEvaluator(curves, catalog, {clip["id"]: prof})

    f = lite.features(one_clip_sheet(sheet, clip["id"], speed=1))

    t = np.arange(150)
    assert np.allclose(f.bright[:150], (t % 60) / 60, atol=1e-6)
    assert f.motion[0] == 0  # 素材の頭
    assert np.allclose(f.motion[1:150], 0.001)
    assert np.allclose(f.hist[:150, 5], 1)


def test_profiled_clip_holds_frames_when_slow(envelope, catalog):
    """半分の速さでは同じ絵が 2 フレーム続くので、動きは 1 フレームおきに 0 になる。"""
    sheet = envelope["cue_sheet"]
    clip = catalog["clips"][0]
    prof = ramp_profile(step_fps=FPS * clip["native_bpm"] / sheet["global"]["bpm"] * 1.0001)
    lite = LiteEvaluator(S.synth_curves(sheet, envelope["song_id"]), catalog, {clip["id"]: prof})

    f = lite.features(one_clip_sheet(sheet, clip["id"], speed=0.5))

    assert np.allclose(f.motion[1:21], [0, 0.001] * 10)


def test_split_shrinks_motion_of_profiled_clip(envelope, catalog):
    sheet = envelope["cue_sheet"]
    clip = catalog["clips"][0]
    prof = ramp_profile(step_fps=FPS * clip["native_bpm"] / sheet["global"]["bpm"] * 1.0001)
    lite = LiteEvaluator(S.synth_curves(sheet, envelope["song_id"]), catalog, {clip["id"]: prof})
    split = [{"type": "split", "driver": "const", "amount": 1.0}]  # 4 分割

    plain = lite.features(one_clip_sheet(sheet, clip["id"]))
    tiled = lite.features(one_clip_sheet(sheet, clip["id"], preset_effects=split))

    assert np.allclose(tiled.motion[1:100], STAGE_MOTION["split"][3] * plain.motion[1:100])
