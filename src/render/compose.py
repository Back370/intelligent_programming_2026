"""素材の切替 (transition) の合成。フレームは (高さ, 幅, 3) の uint8 (RGB)。

progress は切替の進み具合 (0 で前の素材だけ、1 で次の素材だけ)。
"""

from __future__ import annotations

import numpy as np

GLITCH_BLOCK = 8
"""glitch で入れ替える横帯の高さ (ピクセル)。"""


def crossfade(prev: np.ndarray, nxt: np.ndarray, progress: float) -> np.ndarray:
    a = float(np.clip(progress, 0.0, 1.0))
    return (prev.astype(np.float32) * (1 - a) + nxt.astype(np.float32) * a).round().astype(np.uint8)


def wipe(prev: np.ndarray, nxt: np.ndarray, progress: float) -> np.ndarray:
    """左から右へ次の素材に塗り替える。"""
    out = prev.copy()
    x = int(round(np.clip(progress, 0.0, 1.0) * prev.shape[1]))
    out[:, :x] = nxt[:, :x]
    return out


def glitch(prev: np.ndarray, nxt: np.ndarray, progress: float, seed: int, frame: int) -> np.ndarray:
    """横帯ごとに前の素材から次の素材へ切り替え、帯を左右にずらす。

    帯ごとの切り替わる時刻は切替 1 回ぶん (seed) で固定し、各帯は一度だけ次の素材に変わる
    (毎フレームでたらめに入れ替えると明暗が往復し、点滅の門番に引っかかるため)。
    ずらし方はフレーム (frame) ごとに変える。同じ seed と frame なら同じ絵になる。
    """
    h, w = prev.shape[:2]
    n_blocks = (h + GLITCH_BLOCK - 1) // GLITCH_BLOCK
    switch_at = np.random.default_rng(seed).random(n_blocks)
    rng = np.random.default_rng([seed, frame])
    out = prev.copy()
    for k in range(n_blocks):
        y = k * GLITCH_BLOCK
        src = nxt if progress >= switch_at[k] else prev
        shift = int(rng.integers(-w // 8, w // 8 + 1)) if rng.random() < 0.3 else 0
        out[y : y + GLITCH_BLOCK] = np.roll(src[y : y + GLITCH_BLOCK], shift, axis=1)
    return out


def blend(
    kind: str, prev: np.ndarray, nxt: np.ndarray, progress: float, seed: int = 0, frame: int = 0
) -> np.ndarray:
    """切替方 kind (crossfade / wipe / glitch) で 2 つのフレームを合成する。

    seed と frame は glitch だけが使う (切替 1 回ごとの種と、フレーム番号)。
    """
    if kind == "crossfade":
        return crossfade(prev, nxt, progress)
    if kind == "wipe":
        return wipe(prev, nxt, progress)
    if kind == "glitch":
        return glitch(prev, nxt, progress, seed, frame)
    raise ValueError(f"合成できない切替方: {kind}")
