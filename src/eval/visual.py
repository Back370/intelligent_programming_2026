"""映像のフレームごとの特徴: 明るさ・変化・動き・点滅。

ルール評価 (rule_eval.py) と素材カタログ (src/render/build_catalog.py) で同じ計算を使う
(docs/data_model.md §6)。フレームは RGB の uint8 で、(フレーム数, 高さ, 幅, 3)。

点滅の数え方 (WCAG 2.x の「一般閃光」にならう):
- 画面を FLASH_GRID のブロックに分け、ブロックの平均輝度を前のフレームと比べる
  (画素ごとに比べると、細かい模様が動くだけで点滅と数えてしまうため)
- 画面の FLASH_AREA 以上のブロックで輝度が FLASH_DELTA 以上上がる (下がる) フレームを
  「明るくなる (暗くなる) 変化」とする。両方が FLASH_AREA を超えたら、多いほうの向きにする。
  同じ向きに続くフレームは 1 回の変化にまとめる
- 向きの逆の変化 2 回 (明→暗、暗→明) で 1 回の点滅と数える
- 点滅の上限は 1 秒あたり 3 回 (門番。docs/architecture.md §6.1)
"""

from __future__ import annotations

import numpy as np

FLASH_DELTA = 0.1
"""点滅と見なす輝度の変化 (0〜1)。"""
FLASH_AREA = 0.25
"""点滅と見なす画面の割合。"""
FLASH_GRID = (6, 8)
"""輝度を比べるブロックの数 (縦, 横)。160×120 なら 1 ブロック 20×20 ピクセル。"""
FLASH_LIMIT_PER_SEC = 3.0
ANALYSIS_SIZE = (160, 120)
"""ルール評価と点滅のガードが映像を測る大きさ (幅, 高さ)。"""

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def decode_jpeg_for_analysis(data: bytes) -> np.ndarray:
    """JPEG のバイト列を、測る大きさ (ANALYSIS_SIZE) の RGB にする。

    ルール評価 (frames.json の JPEG を読む) とレンダラの点滅のガード (書き出す前に同じ JPEG に
    して測る) で同じ読み方をする。JPEG の誤差で明るさの変化が閾値の上下に分かれ、
    ガードと評価で点滅の数がずれないようにするため。
    """
    import cv2

    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    if img is None:
        raise ValueError("JPEG として読めない")
    if (img.shape[1], img.shape[0]) != ANALYSIS_SIZE:
        img = cv2.resize(img, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img[:, :, ::-1])


def luma(frames: np.ndarray) -> np.ndarray:
    """輝度 (0〜1) の (フレーム数, 高さ, 幅)。"""
    return (frames.astype(np.float32) @ _LUMA) / 255.0


def mean_luma(lum: np.ndarray) -> np.ndarray:
    return lum.mean(axis=(1, 2))


def frame_diff(lum: np.ndarray) -> np.ndarray:
    """前のフレームとの輝度の差の平均 (0〜1)。最初のフレームは 0。"""
    d = np.zeros(len(lum), dtype=np.float32)
    if len(lum) > 1:
        d[1:] = np.abs(np.diff(lum, axis=0)).mean(axis=(1, 2))
    return d


def flow_magnitude(lum: np.ndarray) -> np.ndarray:
    """オプティカルフロー (Farneback) の大きさの平均。画面の幅に対する 1 フレームあたりの割合。"""
    import cv2

    n, _, w = lum.shape
    out = np.zeros(n, dtype=np.float32)
    img = (np.clip(lum, 0, 1) * 255).astype(np.uint8)
    for i in range(1, n):
        flow = cv2.calcOpticalFlowFarneback(img[i - 1], img[i], None, 0.5, 2, 9, 2, 5, 1.1, 0)
        out[i] = float(np.sqrt((flow**2).sum(axis=2)).mean()) / w
    return out


def block_means(lum: np.ndarray, grid: tuple[int, int] = FLASH_GRID) -> np.ndarray:
    """ブロックごとの平均輝度の (フレーム数, 縦のブロック数, 横のブロック数)。"""
    n, h, w = lum.shape
    gy, gx = min(grid[0], h), min(grid[1], w)
    by, bx = h // gy, w // gx
    return lum[:, : by * gy, : bx * gx].reshape(n, gy, by, gx, bx).mean(axis=(2, 4))


def change_sign(d: np.ndarray, delta: float = FLASH_DELTA, area: float = FLASH_AREA) -> int:
    """ブロックごとの輝度の差 d から、大きな変化の向き (+1 / -1 / 0) を決める。"""
    return int(change_signs(d[None], delta, area)[0])


def change_signs(d: np.ndarray, delta: float = FLASH_DELTA, area: float = FLASH_AREA) -> np.ndarray:
    """change_sign をフレームごとにまとめて計算する。d は (フレーム数, …) のブロックごとの差。"""
    flat = d.reshape(len(d), -1)
    up, down = (flat >= delta).mean(axis=1), (flat <= -delta).mean(axis=1)
    sign = np.where(up >= down, 1, -1).astype(np.int8)
    sign[np.maximum(up, down) < area] = 0
    return sign


def transitions(lum: np.ndarray) -> np.ndarray:
    """フレームごとの輝度の大きな変化: 明るくなる +1 / 暗くなる -1 / なし 0。

    同じ向きの変化が続くフレームは、最初のフレームだけに印を付ける (1 回の変化にまとめる)。
    """
    n = len(lum)
    raw = np.zeros(n, dtype=np.int8)
    if n > 1:
        d = np.diff(block_means(lum), axis=0)
        raw[1:] = change_signs(d)
    out = raw.copy()
    out[1:][raw[1:] == raw[:-1]] = 0
    return out


def flash_frames(trans: np.ndarray) -> np.ndarray:
    """点滅 (向きの逆の変化 2 回) が完成したフレームに 1 を付ける。"""
    out = np.zeros(len(trans), dtype=np.int8)
    pending = 0
    for i, s in enumerate(trans):
        if s == 0:
            continue
        if pending and s != pending:
            out[i] = 1
            pending = 0
        else:
            pending = int(s)
    return out


def flash_rate_max(flashes: np.ndarray, fps: float) -> float:
    """1 秒の窓をずらしながら数えた、点滅の回数の最大 (1 秒あたり)。"""
    win = max(1, int(round(fps)))
    if len(flashes) <= win:  # 1 秒に満たない映像は全体を 1 つの窓とみなす
        return float(flashes.sum())
    c = np.concatenate([[0], np.cumsum(flashes)])
    return float((c[win:] - c[:-win]).max())
