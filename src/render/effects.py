"""音に合わせた加工 (RND-02)。docs/data_model.md §3.1 の effects[]。

cue の effects[] を 1 つずつ、curves.json の driver の値 (0〜1) × amount の強さでかける。

| type       | 加工                                                     |
|------------|----------------------------------------------------------|
| brightness | 明るくする (強さ 1 で 2 倍)                               |
| zoom       | 中央を拡大する (強さ 1 で 1.5 倍)                         |
| rgb_shift  | 赤を左、青を右にずらす (強さ 1 で幅の 4%)                  |
| hue_shift  | 色相を回す (強さ 1 で 180 度)                             |
| strobe     | driver の立ち上がりで白く光らせ、すぐに消す                |

最後に FlashGuard をかけ、出力する映像の点滅が 1 秒あたり 3 回 (門番) を超えないようにする
(素材そのものの点滅も含めて数える。docs/architecture.md §6.1 の門番)。
"""

from __future__ import annotations

from collections import deque

import numpy as np

from src import trace
from src.eval import visual

STROBE_TRIGGER = 0.5
"""driver がこの値を下から超えたフレームで strobe を光らせる。"""
STROBE_MIN_GAP_SEC = 0.4
"""strobe どうしの最小の間隔。strobe だけで 1 秒 2.5 回までにする。"""
STROBE_DECAY = 0.5
"""strobe の白の濃さの、1 フレームごとの減り方。"""
ZOOM_MAX = 0.5
RGB_SHIFT_MAX = 0.04
HUE_SHIFT_MAX = 90
"""OpenCV の色相は 0〜179 なので、90 で 180 度。"""

GUARD_SIZE = visual.ANALYSIS_SIZE
"""FlashGuard が明るさを測る大きさ (ルール評価と同じ)。"""
GUARD_MAX_FLASHES = 2
"""ガードが許す 1 秒あたりの点滅。門番 (3 回) より 1 回少なくし、余裕を持たせる。"""


def _zoom(frame: np.ndarray, factor: float) -> np.ndarray:
    import cv2

    if factor <= 1.0001:
        return frame
    h, w = frame.shape[:2]
    ch, cw = max(1, int(round(h / factor))), max(1, int(round(w / factor)))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(frame[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def _rgb_shift(frame: np.ndarray, px: int) -> np.ndarray:
    if px == 0:
        return frame
    out = frame.copy()
    out[:, :, 0] = np.roll(frame[:, :, 0], -px, axis=1)
    out[:, :, 2] = np.roll(frame[:, :, 2], px, axis=1)
    return out


def _hue_shift(frame: np.ndarray, shift: int) -> np.ndarray:
    import cv2

    if shift == 0:
        return frame
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + shift) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _toward_white(frame: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return frame
    f = frame.astype(np.float32)
    return (f + (255.0 - f) * alpha).round().astype(np.uint8)


class FlashGuard:
    """出力するフレームの点滅を数え、1 秒の窓で GUARD_MAX_FLASHES 回を超えそうなら変化を抑える。

    点滅の数え方は src/eval/visual.py と同じ (ブロックの平均輝度で比べ、向きの逆の大きな変化 2 回で
    1 回)。閾値をずらすと明暗の向きの判定が逆になることがあるので、閾値はそろえ、
    許す回数 (GUARD_MAX_FLASHES) を門番より少なくして余裕を持たせる。
    超えそうなフレームは前に出したフレームと混ぜ、大きな変化にならないところまで戻す。

    jpeg_quality を渡すと、その画質の JPEG にして読み直した絵で数える (ルール評価が読むのと同じ絵)。
    多くのブロックが閾値ぎりぎりで変わる素材では、JPEG の誤差だけで数が 1 秒 2 回ほどずれるため
    (113 秒の曲で、ガードは 2 回に抑えたのに評価では 4 回になった)。
    """

    def __init__(self, fps: int = 30, jpeg_quality: int | None = None) -> None:
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        self.prev_lum: np.ndarray | None = None
        self.prev_out: np.ndarray | None = None
        self.last_raw = 0
        self.pending = 0
        self.flashes: deque[int] = deque()
        self.damped = 0
        """変化を抑えたフレームの数 (確認用)。"""

    def _lum(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        if self.jpeg_quality is not None:
            from src.render.render import encode_jpeg  # render が effects を読むので、ここで読む

            small = visual.decode_jpeg_for_analysis(encode_jpeg(frame, self.jpeg_quality))
        else:
            small = cv2.resize(frame, GUARD_SIZE, interpolation=cv2.INTER_AREA)
        return visual.block_means(visual.luma(small[None]))[0]

    def _raw(self, lum: np.ndarray) -> int:
        return visual.change_sign(lum - self.prev_lum)

    def __call__(self, frame: np.ndarray, i: int) -> np.ndarray:
        while self.flashes and self.flashes[0] <= i - self.fps:
            self.flashes.popleft()
        lum = self._lum(frame)
        if self.prev_lum is None:
            self.prev_lum, self.prev_out = lum, frame
            trace.note(guard={"change": 0, "flashes_in_1s": 0, "damped": False})
            return frame
        raw = self._raw(lum)
        completes = raw != 0 and raw != self.last_raw and self.pending and raw != self.pending
        damped = bool(completes and len(self.flashes) >= GUARD_MAX_FLASHES)
        if damped:
            frame, lum, raw = self._damp(frame)
            self.damped += 1
        trace.note(guard={"change": raw, "flashes_in_1s": len(self.flashes), "damped": damped})
        if raw != 0 and raw != self.last_raw:  # 変化の始まり (同じ向きが続くときは数えない)
            if self.pending and raw != self.pending:
                self.flashes.append(i)
                self.pending = 0
            else:
                self.pending = raw
        self.last_raw = raw
        self.prev_lum, self.prev_out = lum, frame
        return frame

    def _damp(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """前のフレームと混ぜ、大きな変化にならない最も frame に近い絵を探す。"""
        lo, hi = 0.0, 1.0
        best = self.prev_out
        for _ in range(6):
            a = (lo + hi) / 2
            cand = (self.prev_out * (1 - a) + frame * a).round().astype(np.uint8)
            if self._raw(self._lum(cand)) == 0:
                lo, best = a, cand
            else:
                hi = a
        return best, self._lum(best), 0


class CurveEffects:
    """cue の effects[] を curves.json の値でかけ、最後に FlashGuard をかける。

    render.py の effect_fn に渡す。フレームは曲の頭から順に 1 枚ずつ渡すこと (状態を持つ)。
    jpeg_quality は FlashGuard に渡す (書き出す JPEG の画質)。
    """

    def __init__(
        self, curves: dict, fps: int = 30, guard: bool = True, jpeg_quality: int | None = None
    ) -> None:
        self.curves = curves
        self.fps = fps
        self.guard = FlashGuard(fps, jpeg_quality) if guard else None
        self._strobe_alpha = 0.0
        self._last_strobe = -(10**9)

    def value(self, driver: str, i: int) -> float:
        series = self.curves[driver]
        return float(series[min(i, len(series) - 1)])

    def _strobe(self, effect: dict, i: int) -> None:
        v, prev = self.value(effect["driver"], i), self.value(effect["driver"], max(0, i - 1))
        rising = v >= STROBE_TRIGGER > prev
        if rising and i - self._last_strobe >= STROBE_MIN_GAP_SEC * self.fps:
            self._strobe_alpha = max(self._strobe_alpha, float(effect["amount"]))
            self._last_strobe = i

    def __call__(self, frame: np.ndarray, cue: dict, i: int) -> np.ndarray:
        gain, zoom, shift_px, hue = 0.0, 1.0, 0, 0
        w = frame.shape[1]
        tracing = trace.active()
        applied = []
        for e in cue["effects"]:
            s = self.value(e["driver"], i) * float(e["amount"])
            if tracing:
                applied.append(
                    {
                        "type": e["type"],
                        "driver": e["driver"],
                        "driver_value": self.value(e["driver"], i),
                        "amount": e["amount"],
                        "strength": s,
                    }
                )
            if e["type"] == "brightness":
                gain += s
            elif e["type"] == "zoom":
                zoom *= 1 + ZOOM_MAX * s
            elif e["type"] == "rgb_shift":
                shift_px += int(round(RGB_SHIFT_MAX * w * s))
            elif e["type"] == "hue_shift":
                hue += int(round(HUE_SHIFT_MAX * s))
            elif e["type"] == "strobe":
                self._strobe(e, i)
        out = _zoom(frame, zoom)
        out = _rgb_shift(out, shift_px)
        out = _hue_shift(out, hue)
        if gain > 0:
            out = np.clip(out.astype(np.float32) * (1 + gain), 0, 255).astype(np.uint8)
        out = _toward_white(out, self._strobe_alpha)
        if tracing:
            trace.note(
                effects=applied,
                applied={
                    "brightness_gain": gain,
                    "zoom": zoom,
                    "rgb_shift_px": shift_px,
                    "hue_shift": hue,
                    "strobe_white": self._strobe_alpha,
                    "strobe_fired": self._last_strobe == i,
                },
            )
        self._strobe_alpha *= STROBE_DECAY
        if self._strobe_alpha < 0.02:
            self._strobe_alpha = 0.0
        if self.guard is not None:
            out = self.guard(out, i)
        return out
