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


def colorful():
    """左右・上下で色の違う絵 (鏡や分割の向きを確かめる)。"""
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:, : W // 2, 0] = 255  # 左は赤
    frame[:, W // 2 :, 2] = 255  # 右は青
    frame[H // 2 :, :, 1] = 128  # 下は緑を混ぜる
    return frame


def with_beats(n, every, **series):
    """every フレームごとに拍の頭がある curves。"""
    c = curves(n, **series)
    c["beats"] = [1 if i % every == 0 else 0 for i in range(n)]
    return c


def test_mono_removes_color():
    eff = fx.CurveEffects(curves(), guard=False)
    out = eff(colorful(), cue(("mono", "const", 1.0)), 0)
    assert (out.max(axis=2) - out.min(axis=2)).max() <= 1


def test_invert_flips_only_from_half_strength():
    eff = fx.CurveEffects(curves(), guard=False)
    assert eff(gray(40), cue(("invert", "const", 1.0)), 0).mean() == pytest.approx(215)
    assert eff(gray(40), cue(("invert", "const", 0.4)), 1).mean() == pytest.approx(40)


def test_mirror_reflects_left_half_then_quadrant():
    eff = fx.CurveEffects(curves(), guard=False)
    half = eff(colorful(), cue(("mirror", "const", 0.3)), 0)
    assert (half == half[:, ::-1]).all()  # 左右対称
    assert half[:, :, 2].max() == 0  # 右の青は消える
    quad = eff(colorful(), cue(("mirror", "const", 1.0)), 1)
    assert (quad == quad[::-1]).all() and (quad == quad[:, ::-1]).all()


def test_split_count_steps():
    assert [fx.split_count(s) for s in (0, 0.23, 0.25, 0.5, 0.75, 1.0)] == [1, 1, 2, 3, 4, 4]
    # 拍の頭のフレームの丸めで 0.25 をわずかに下回っても、段階は下がらない
    assert fx.split_count(0.249) == 2


def test_split_tiles_the_picture():
    eff = fx.CurveEffects(curves(), guard=False)
    out = eff(colorful(), cue(("split", "const", 0.3)), 0)  # 2×2
    # 左上のタイルの中で、左が赤・右が青になっている
    assert out[5, 5, 0] > 200 and out[5, W // 2 - 5, 2] > 200
    assert out[5, W // 2 + 5, 0] > 200  # 右上のタイルも左が赤


def test_split_grows_over_the_cue_on_beats():
    # 4 小節 (1 小節 = 20 フレーム) の cue で、小節ごとに 1→2→3→4 分割になる
    n = 80
    c = with_beats(n, 5)
    eff = fx.CurveEffects(c, guard=False, bar_frame=lambda b: b * 20)
    the_cue = {**cue(("split", "cue_phase", 1.0)), "bar": 0, "n_bars": 4}
    counts = []
    for i in range(n):
        eff(colorful(), the_cue, i)
        counts.append(eff.latched("cue_phase", i, the_cue))
    tiles = [fx.split_count(v) for v in counts]
    assert tiles[0] == 1 and tiles[25] == 2 and tiles[45] == 3 and tiles[65] == 4
    # 変わるのは拍の頭 (5 の倍数) だけ
    assert all(i % 5 == 0 for i in range(1, n) if tiles[i] != tiles[i - 1])


def test_bar_phase_steps_every_beat():
    # 1 小節 = 4 拍 = 20 フレーム。拍の頭ごとに 1→2→3→4 分割になり、小節の頭で 1 に戻る
    n = 40
    eff = fx.CurveEffects(with_beats(n, 5), guard=False, bar_frame=lambda b: b * 20)
    the_cue = {**cue(("split", "bar_phase", 1.0)), "bar": 0, "n_bars": 2}
    tiles = [fx.split_count(eff.latched("bar_phase", i, the_cue)) for i in range(n)]
    assert tiles[::5] == [1, 2, 3, 4, 1, 2, 3, 4]


def test_step_effects_hold_until_next_beat():
    # snare が拍の頭で鳴って減っていっても、反転は次の拍の頭まで続く
    n = 20
    snare = [
        1.0 if i == 10 else max(0.0, 1.0 - 0.3 * (i - 10)) if i > 10 else 0.0 for i in range(n)
    ]
    eff = fx.CurveEffects(with_beats(n, 10, snare=snare), guard=False)
    c = cue(("invert", "snare", 1.0))
    out = [eff(gray(40), c, i).mean() for i in range(n)]
    assert out[:10] == [pytest.approx(40)] * 10
    assert out[10:] == [pytest.approx(215)] * 10


def test_rotate_keeps_size_and_fills_corners():
    frame = colorful()
    eff = fx.CurveEffects(curves(), guard=False)
    out = eff(frame, cue(("rotate", "const", 0.25)), 0)  # 45 度
    assert out.shape == frame.shape
    assert out[0, 0].sum() > 0  # 隅が黒くならない (折り返した絵で埋める)


def test_pixelate_makes_blocks():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    eff = fx.CurveEffects(curves(), guard=False)
    out = eff(frame, cue(("pixelate", "const", 1.0)), 0)
    block = round(fx.PIXELATE_MAX * W)
    assert (out[:block, :block] == out[0, 0]).all()


def test_feedback_leaves_a_trail():
    # 明るい点が消えたあとも、残像が残る
    dot = gray(0)
    dot[H // 2 - 5 : H // 2 + 5, W // 2 - 5 : W // 2 + 5] = 255
    eff = fx.CurveEffects(curves(), guard=False)
    c = cue(("feedback", "const", 1.0))
    eff(dot, c, 0)
    after = eff(gray(0), c, 1)
    assert after.max() > 150
    # かけない cue に替わると、残像は消える
    assert eff(gray(0), cue(), 2).max() == 0


def test_invert_on_snare_stays_under_flash_limit():
    # 1 秒 6 回の snare で反転しても、出力の点滅は 3 回まで
    hits = [1.0 if i % 5 == 0 else 0.0 for i in range(90)]
    eff = fx.CurveEffects(with_beats(90, 5, snare=hits))
    out = run(eff, [gray(60)] * 90, cue(("invert", "snare", 1.0)))
    assert flash_rate(out) <= 3
