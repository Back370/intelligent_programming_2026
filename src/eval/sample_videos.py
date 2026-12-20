"""ルール評価を確かめるテスト動画 (docs/testing.md §3) と、それに合わせる曲の curves.json。

曲は、キューシートの区間 (ラベル) から curves.json を合成する (synth_curves)。抽出 (librosa) を
通さずに、拍・キック・エネルギーが分かっている曲で採点を確かめられる。

テスト動画は、その curves.json とキューシートから合成する (make_video)。

- good: 区間ごとに色と模様を変え、曲のエネルギーに合わせて動きと明るさを上げ、キックで明るくする
  → 合格
- late: good を 4 フレーム (133ms) 遅らせる → 不合格 (sync が低い、遅れを検出)
- offbeat: キックで明るくする代わりに、裏拍で明るくする → 不合格 (sync が低い、裏拍を検出)
- static: 曲に反応しない (一定の動きと明るさ、色も一定) → 不合格 (arc・sync が低い)
- flashing: 1 秒 3.5 回の明暗の点滅と、半小節ごとの素材の切替 → 門番で不合格 (点滅・切替過多)

フレームは 160×120 の RGB (ルール評価が測る大きさ)。
"""

from __future__ import annotations

import numpy as np

FPS = 30
SIZE = (120, 160)
"""(高さ, 幅)。"""
KINDS = ("good", "late", "offbeat", "static", "flashing")
LATE_FRAMES = 4

LABEL_ENERGY = {"intro": 0.3, "verse": 0.5, "break": 0.2, "outro": 0.3, "drop": 0.95}
"""区間のラベルごとの曲のエネルギー。build は区間の中で 0.4 から 0.85 へ上げる。"""
LABEL_KICK = {"intro": 0.6, "verse": 0.8, "build": 0.8, "drop": 1.0, "break": 0.0, "outro": 0.6}
"""ラベルごとのキックの強さ (break はキックなし)。"""


# ── 曲 (curves.json) ─────────────────────────────────────────


def _bar_start_frames(sheet: dict, n: int, bar_offset_sec: float = 0.0) -> list[int]:
    """小節ごとの最初のフレーム。最後に n を足す (docs/data_model.md §1 の小節の決まり)。"""
    g = sheet["global"]
    heads = [(bar_offset_sec + b * g["bar_sec"]) * FPS for b in range(1, g["n_bars"])]
    return [0] + [min(n, int(round(h))) for h in heads] + [n]


def synth_curves(sheet: dict, song_id: str = "0123456789ab") -> dict:
    """キューシートの区間から curves.json (curves-1) を作る。曲の長さは n_bars 小節ちょうど。"""
    g = sheet["global"]
    n = int(round(g["n_bars"] * g["bar_sec"] * FPS))
    beat_frames = 60 / g["bpm"] * FPS
    starts = _bar_start_frames(sheet, n)

    energy = np.zeros(n)
    kick_amp = np.zeros(n)
    for sec in sheet["sections"]:
        lo, hi = starts[sec["bars"][0]], starts[sec["bars"][1] + 1]
        if sec["label"] == "build":
            energy[lo:hi] = np.linspace(0.4, 0.85, hi - lo)
        else:
            energy[lo:hi] = LABEL_ENERGY[sec["label"]]
        kick_amp[lo:hi] = LABEL_KICK[sec["label"]]

    t = np.arange(n)
    beat_pos = t / beat_frames
    beat_idx = np.floor(beat_pos + 1e-9).astype(int)
    since = t - np.round(beat_idx * beat_frames)  # 拍の頭からのフレーム数
    beats = np.zeros(n, dtype=int)
    beat_heads = np.round(np.arange(0, n / beat_frames) * beat_frames).astype(int)
    beats[np.unique(beat_heads.clip(0, n - 1))] = 1
    downbeats = beats * (beat_idx % 4 == 0)
    decay = np.exp(-np.maximum(since, 0) / 2.0)
    kick = kick_amp * decay
    snare = np.where(beat_idx % 2 == 1, 0.8 * decay, 0.0) * (kick_amp > 0)
    off_since = t - np.round((beat_idx + 0.5) * beat_frames)
    hihat = np.where(off_since >= 0, 0.6 * np.exp(-off_since / 1.5), 0.0)
    rms = np.clip(energy * (0.8 + 0.2 * kick), 0, 1)
    low = np.clip(energy * (0.4 + 0.6 * kick), 0, 1)
    high = np.clip(0.3 * energy + 0.5 * hihat, 0, 1)
    mid = np.clip(0.5 * energy + 0.3 * snare, 0, 1)

    def r(x: np.ndarray) -> list[float]:
        return [round(float(v), 4) for v in np.clip(x, 0, 1)]

    return {
        "schema_version": "curves-1",
        "song_id": song_id,
        "fps": FPS,
        "duration_sec": round(n / FPS, 3),
        "n_frames": n,
        "bar_offset_sec": 0.0,
        "beats": beats.tolist(),
        "downbeats": downbeats.astype(int).tolist(),
        "kick": r(kick),
        "snare": r(snare),
        "hihat": r(hihat),
        "low": r(low),
        "mid": r(mid),
        "high": r(high),
        "rms": r(rms),
        "centroid": r(0.3 + 0.4 * high),
        "onset": r(np.maximum(kick, snare)),
        "beat_phase": [round(float(v), 4) for v in np.clip(beat_pos - beat_idx, 0, 0.9999)],
    }


# ── テスト動画 ────────────────────────────────────────────────


def _texture(rng: np.random.Generator) -> np.ndarray:
    """ぼかした雲模様 (0〜1)。横に 2 周ぶん並べ、動かしても端が切れないようにする。"""
    import cv2

    h, w = SIZE
    noise = rng.random((h // 8, w // 8)).astype(np.float32)
    tex = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    tex = (tex - tex.min()) / (np.ptp(tex) + 1e-6)
    return np.concatenate([tex, tex], axis=1)


def _hsv_frame(tex: np.ndarray, hue: float, value: float) -> np.ndarray:
    import cv2

    h, w = tex.shape
    hsv = np.empty((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = int(hue) % 180
    hsv[..., 1] = 200
    hsv[..., 2] = np.clip(tex * value * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _bar_energy(curves: dict, sheet: dict) -> np.ndarray:
    """フレームごとの、その小節の曲のエネルギー (0〜1)。ルール評価と同じ測り方。"""
    n = curves["n_frames"]
    mix = (np.asarray(curves["rms"]) + np.asarray(curves["low"]) + np.asarray(curves["kick"])) / 3
    edges = _bar_start_frames(sheet, n, curves["bar_offset_sec"])
    spans = list(zip(edges[:-1], edges[1:], strict=True))
    vals = [mix[a:b].mean() if b > a else 0.0 for a, b in spans]
    lo, hi = np.percentile(vals, [5, 95])
    out = np.empty(n)
    for (a, b), v in zip(spans, vals, strict=True):
        out[a:b] = np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)
    return out


def _section_index(curves: dict, sheet: dict) -> np.ndarray:
    """フレームごとの区間の番号。"""
    n = curves["n_frames"]
    edges = _bar_start_frames(sheet, n, curves["bar_offset_sec"])
    out = np.zeros(n, dtype=int)
    for k, sec in enumerate(sheet["sections"]):
        out[edges[sec["bars"][0]] :] = k
    return out


def make_video(kind: str, curves: dict, sheet: dict, seed: int = 0) -> np.ndarray:
    """テスト動画 (フレーム数, 120, 160, 3) の RGB を作る。kind は KINDS のどれか。"""
    if kind not in KINDS:
        raise ValueError(f"kind は {KINDS} のどれか: {kind}")
    rng = np.random.default_rng(seed)
    n = curves["n_frames"]
    w = SIZE[1]
    texes = [_texture(rng) for _ in range(4)]
    if kind == "flashing":
        half_bar = int(sheet["global"]["bar_sec"] * FPS / 2)
        frames = []
        for i in range(n):
            tex = texes[(i // half_bar) % len(texes)][:, :w]  # 半小節ごとに素材を切り替える
            on = int(i * 7 / FPS) % 2 == 0  # 1 秒に 7 回の明暗の入れ替わり = 3.5 回の点滅
            frames.append(_hsv_frame(tex, 0, 1.0 if on else 0.08))
        return np.stack(frames)
    if kind == "static":
        return np.stack(
            [_hsv_frame(texes[0][:, (i // 3) % w : (i // 3) % w + w], 100, 0.6) for i in range(n)]
        )

    energy = _bar_energy(curves, sheet)
    section = _section_index(curves, sheet)
    kick = np.asarray(curves["kick"], dtype=float)
    if kind == "offbeat":
        kick = np.roll(kick, int(round(60 / sheet["global"]["bpm"] * FPS / 2)))
    frames, x = [], 0.0
    for i in range(n):
        x = (x + 0.5 + 4.0 * energy[i]) % w  # 盛り上がるほど速く動く
        k = section[i]
        tex = texes[k % len(texes)][:, int(x) : int(x) + w]
        frames.append(_hsv_frame(tex, (k * 47) % 180, 0.35 + 0.4 * energy[i] + 0.25 * kick[i]))
    video = np.stack(frames)
    if kind == "late":
        video = np.concatenate([np.repeat(video[:1], LATE_FRAMES, axis=0), video[:-LATE_FRAMES]])
    return video
