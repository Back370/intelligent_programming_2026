import numpy as np
import pytest

pytest.importorskip("cv2")

from src.eval import visual  # noqa: E402
from src.render import effects as fx  # noqa: E402

H, W = 120, 160


def gray(v=100):
    return np.full((H, W, 3), v, dtype=np.uint8)


def curves(n=90, **series):
    base = {k: [0.0] * n for k in ("kick", "snare", "hihat", "low", "mid", "high", "rms")}
    base["beat_phase"] = [0.0] * n
    base.update(series)
    return base


def cue(*effects):
    return {"clip": "x", "effects": [{"type": t, "driver": d, "amount": a} for t, d, a in effects]}


def run(eff, frames, c):
    return [eff(f, c, i) for i, f in enumerate(frames)]


def flash_rate(frames):
    lum = visual.luma(np.stack(frames))
    return visual.flash_rate_max(visual.flash_frames(visual.transitions(lum)), 30)


def test_plain_cue_leaves_frame_unchanged():
    eff = fx.CurveEffects(curves(kick=[1.0] * 90))
    assert (eff(gray(), cue(), 0) == gray()).all()


def test_brightness_follows_driver():
    eff = fx.CurveEffects(curves(kick=[0.0, 1.0]), guard=False)
    c = cue(("brightness", "kick", 0.5))
    assert eff(gray(), c, 0).mean() == pytest.approx(100)
    assert eff(gray(), c, 1).mean() == pytest.approx(150)


def test_zoom_magnifies_center():
    frame = gray(0)
    frame[:, : W // 2] = 255  # 左半分が白
    eff = fx.CurveEffects(curves(kick=[1.0]), guard=False)
    out = eff(frame, cue(("zoom", "kick", 1.0)), 0)
    assert out.shape == frame.shape
    assert out[:, : W // 2].mean() > 250 and out[:, -W // 4 :].mean() < 5


def test_rgb_shift_moves_red_and_blue():
    frame = gray(0)
    frame[:, 80] = 255
    eff = fx.CurveEffects(curves(high=[1.0]), guard=False)
    out = eff(frame, cue(("rgb_shift", "high", 1.0)), 0)
    px = round(fx.RGB_SHIFT_MAX * W)
    assert out[0, 80 - px, 0] == 255 and out[0, 80 + px, 2] == 255 and out[0, 80, 1] == 255


def test_hue_shift_changes_color():
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:, :, 0] = 255  # 赤
    eff = fx.CurveEffects(curves(rms=[1.0]), guard=False)
    out = eff(frame, cue(("hue_shift", "rms", 1.0)), 0)
    assert out[:, :, 0].mean() < 50  # 180 度回すと赤ではなくなる


def test_strobe_flashes_on_rising_driver_and_respects_gap():
    kick = [1.0 if i % 4 == 0 else 0.0 for i in range(30)]  # 0.13 秒ごとの立ち上がり
    eff = fx.CurveEffects(curves(n=30, kick=kick), guard=False)
    out = run(eff, [gray(50)] * 30, cue(("strobe", "kick", 0.6)))
    lit = [i for i, f in enumerate(out) if f.mean() > 150]
    # 4 フレーム目の立ち上がりで光り、0.4 秒 (12 フレーム) 空けてから次を光らせる
    assert lit == [4, 16, 28]


@pytest.mark.parametrize(
    "preset",
    [
        [("strobe", "hihat", 1.0), ("brightness", "hihat", 1.0)],
        [("strobe", "kick", 0.6), ("brightness", "kick", 0.4)],
        [("brightness", "kick", 1.0)],
    ],
)
def test_effects_never_flash_more_than_3_per_sec(preset):
    hits = [1.0 if i % 5 == 0 else 0.0 for i in range(90)]  # 1 秒 6 回の打楽器
    eff = fx.CurveEffects(curves(kick=hits, hihat=hits))
    out = run(eff, [gray(60)] * 90, cue(*preset))
    assert flash_rate(out) <= 3


def test_guard_limits_flashing_clip_itself():
    # 素材そのものが 1 秒 7.5 回点滅しても、出力は 3 回まで
    frames = [gray(250) if (i // 2) % 2 else gray(10) for i in range(90)]
    assert flash_rate(frames) > 3
    eff = fx.CurveEffects(curves())
    out = run(eff, frames, cue())
    assert flash_rate(out) <= 3
    assert eff.guard.damped > 0


def test_guard_measures_the_jpeg_that_rule_eval_reads(monkeypatch):
    # jpeg_quality を渡すと、書き出すのと同じ画質の JPEG にして読み直した絵で数える
    from src.render.render import encode_jpeg

    seen = []
    decode = visual.decode_jpeg_for_analysis

    def spy(data):
        seen.append(data)
        return decode(data)

    monkeypatch.setattr(visual, "decode_jpeg_for_analysis", spy)
    frames = [gray(100), gray(140)]
    eff = fx.CurveEffects(curves(n=2), jpeg_quality=55)
    run(eff, frames, cue())
    assert seen == [encode_jpeg(f, 55) for f in frames]
    # 渡さなければ JPEG にしない (加工だけを確かめるテスト用)
    seen.clear()
    run(fx.CurveEffects(curves(n=2)), frames, cue())
    assert seen == []


def test_decode_jpeg_for_analysis_size():
    from src.render.render import encode_jpeg

    img = visual.decode_jpeg_for_analysis(encode_jpeg(gray(200), 70))
    assert img.shape == (120, 160, 3)
    assert abs(int(img.mean()) - 200) <= 2


def test_guard_leaves_calm_video_alone():
    frames = [gray(100 + (i % 3)) for i in range(60)]
    eff = fx.CurveEffects(curves(n=60))
    out = run(eff, frames, cue())
    assert eff.guard.damped == 0
    assert all((a == b).all() for a, b in zip(out, frames, strict=True))
