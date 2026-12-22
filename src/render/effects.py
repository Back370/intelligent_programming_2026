"""音に合わせた加工 (RND-02)。docs/data_model.md §3.1 の effects[]。

cue の effects[] を 1 つずつ、curves.json の driver の値 (0〜1) × amount の強さでかける。

| type       | 加工                                                     |
|------------|----------------------------------------------------------|
| brightness | 明るくする (強さ 1 で 2 倍)                               |
| zoom       | 中央を拡大する (強さ 1 で 1.5 倍)                         |
| rgb_shift  | 赤を左、青を右にずらす (強さ 1 で幅の 4%)                  |
| hue_shift  | 色相を回す (強さ 1 で 180 度)                             |
| strobe     | driver の立ち上がりで白く光らせ、すぐに消す                |
| mono       | 色を抜く (強さ 1 で白黒)                                  |
| invert     | 強さ 0.5 以上で明暗と色を反転する (ネガ)                  |
| mirror     | 0.25 以上で左半分を右に映す。0.5 以上で左上を 4 方向に映す (万華鏡) |
| split      | 画面を n×n に分けて同じ絵を並べる (強さ 0.25 ごとに 1→2→3→4) |
| rotate     | 中央で回す (強さ 1 で 180 度)。はみ出た隅は折り返した絵で埋める |
| pixelate   | モザイクにする (強さ 1 で 1 ブロック幅の 1/20)            |
| feedback   | 前に出した絵を少し拡大・回転して重ね、残像を尾のように引く (強さ 1 で長く残る) |

driver は curves.json の 8 種類のほかに、レンダラが計算する 2 つを使える。

| driver    | 値                                                          |
|-----------|-------------------------------------------------------------|
| cue_phase | その cue の頭で 0、終わりで 1 に近づく (4 小節かけて分割が増える、色が抜ける、など) |
| bar_phase | 小節の頭で 0、終わりで 1 に近づく (拍の頭では 0 / 0.25 / 0.5 / 0.75)    |
| const     | いつも 1 (cue の間ずっとかける)                              |

段階で変わる加工 (split / mirror / pixelate / invert。STEP_TYPES) は、拍の頭でだけ段階を
切り替える。拍の頭の前後 LATCH_WINDOW フレームの driver の最大で強さを決め、次の拍まで保つ。
driver が減っていく途中で段階が下がると、拍と関係ないところで絵が変わってしまうため
(VJ も分割や反転は拍に合わせて切り替える)。

加工の順: 形 (split → mirror → rotate → zoom → pixelate) → 色 (rgb_shift → hue_shift → mono →
invert → brightness) → feedback → strobe。分割してから鏡に映すと、増えた絵が万華鏡になる。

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
INVERT_AT = 0.5
"""invert の強さがこの値以上のフレームを反転する。"""
SPLIT_MAX = 4
"""split の最大の分割数 (4×4)。"""
ROTATE_MAX = 180.0
"""rotate の強さ 1 の角度 (度)。"""
PIXELATE_MAX = 1 / 20
"""pixelate の強さ 1 のブロックの幅 (画面の幅に対する割合)。"""
FEEDBACK_ZOOM = 1.04
FEEDBACK_TURN = 1.5
"""feedback で前の絵を重ねる前に、1 フレームごとに拡大する倍率と回す角度 (度)。"""
FEEDBACK_DECAY = (0.6, 0.93)
"""feedback の強さ 0 と 1 のときの、残像の 1 フレームごとの残り方。"""

RENDER_DRIVERS = ("cue_phase", "bar_phase", "const")
"""curves.json ではなく、レンダラが計算する driver。"""
STEP_TYPES = ("split", "mirror", "pixelate", "invert")
"""拍の頭でだけ段階を切り替える加工。"""
LATCH_WINDOW = 2
"""拍の頭の前後何フレームの driver の最大を、その拍の強さにするか (打楽器の山と拍の頭の
ずれを吸収する)。"""
STEP_TOLERANCE = 0.05
"""split の段階を決めるときに強さに足す値。拍の頭のフレームの丸めで bar_phase が 0.25 を
わずかに下回り、段階が 1 つ下がるのを防ぐ。"""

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


def _mono(frame: np.ndarray, s: float) -> np.ndarray:
    if s <= 0:
        return frame
    f = frame.astype(np.float32)
    y = f @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return (f + (y[:, :, None] - f) * min(1.0, s)).round().astype(np.uint8)


def _mirror(frame: np.ndarray, s: float) -> np.ndarray:
    if s < 0.25:
        return frame
    h, w = frame.shape[:2]
    out = frame.copy()
    out[:, w - w // 2 :] = frame[:, : w // 2][:, ::-1]
    if s >= 0.5:
        out[h - h // 2 :] = out[: h // 2][::-1]
    return out


def split_count(s: float) -> int:
    """split の強さから、縦横の分割数 (1〜SPLIT_MAX)。"""
    return 1 + min(SPLIT_MAX - 1, int(max(0.0, s) * SPLIT_MAX + STEP_TOLERANCE))


def _split(frame: np.ndarray, n: int) -> np.ndarray:
    import cv2

    if n <= 1:
        return frame
    h, w = frame.shape[:2]
    th, tw = -(-h // n), -(-w // n)
    tile = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    return np.tile(tile, (n, n, 1))[:h, :w]


def _rotate(frame: np.ndarray, deg: float, scale: float = 1.0) -> np.ndarray:
    import cv2

    if abs(deg) < 0.01 and abs(scale - 1) < 1e-4:
        return frame
    h, w = frame.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, scale)
    return cv2.warpAffine(frame, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _pixelate(frame: np.ndarray, s: float) -> np.ndarray:
    import cv2

    h, w = frame.shape[:2]
    block = int(round(PIXELATE_MAX * w * s))
    if block < 2:
        return frame
    small = cv2.resize(
        frame, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA
    )
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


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
    bar_frame は小節の番号から始まりのフレームを返す関数 (render.Timing.bar_frame)。driver の
    cue_phase に使う。渡さなければ curves.json の downbeats の間隔から見積もる。
    """

    def __init__(
        self,
        curves: dict,
        fps: int = 30,
        guard: bool = True,
        jpeg_quality: int | None = None,
        bar_frame=None,
    ) -> None:
        self.curves = curves
        self.fps = fps
        self.guard = FlashGuard(fps, jpeg_quality) if guard else None
        self.bar_frame = bar_frame or _bar_frame_from_curves(curves, fps)
        self.beat_heads = beat_heads(curves)
        self._strobe_alpha = 0.0
        self._last_strobe = -(10**9)
        self._feedback: np.ndarray | None = None
        self._cue: dict | None = None
        self._cue_span = (0, 1)

    def _cue_phase(self, cue: dict, i: int) -> float:
        if cue is not self._cue:
            self._cue = cue
            if "bar" in cue and "n_bars" in cue:
                start = self.bar_frame(cue["bar"])
                self._cue_span = (start, max(start + 1, self.bar_frame(cue["bar"] + cue["n_bars"])))
            else:
                self._cue_span = (i, i + 1)
        start, end = self._cue_span
        return float(np.clip((i - start) / (end - start), 0.0, 1.0))

    def value(self, driver: str, i: int, cue: dict | None = None) -> float:
        if driver == "const":
            return 1.0
        if driver in ("cue_phase", "bar_phase"):
            if cue is None:
                return 0.0
            phase = self._cue_phase(cue, i)
            return phase if driver == "cue_phase" else bar_phase(phase, cue.get("n_bars", 1))
        series = self.curves[driver]
        return float(series[min(i, len(series) - 1)])

    def latched(self, driver: str, i: int, cue: dict) -> float:
        """段階で変わる加工の driver の値。i の直前の拍の頭 (cue の頭より前なら cue の頭) で決め、
        次の拍まで保つ。"""
        self._cue_phase(cue, i)  # cue が替わったら、cue の範囲を求め直す
        head = max(last_head(self.beat_heads, i), self._cue_span[0])
        if driver in RENDER_DRIVERS:
            return self.value(driver, head, cue)
        return peak_near(self.curves[driver], head)

    def _strobe(self, effect: dict, i: int) -> None:
        v, prev = self.value(effect["driver"], i), self.value(effect["driver"], max(0, i - 1))
        rising = v >= STROBE_TRIGGER > prev
        if rising and i - self._last_strobe >= STROBE_MIN_GAP_SEC * self.fps:
            self._strobe_alpha = max(self._strobe_alpha, float(effect["amount"]))
            self._last_strobe = i

    def _apply_feedback(self, out: np.ndarray, s: float) -> np.ndarray:
        """前に出した絵を少し拡大・回転し、明るい方を残して重ねる (残像が渦を巻いて育つ)。"""
        if s <= 0 or self._feedback is None or self._feedback.shape != out.shape:
            self._feedback = out
            return out
        lo, hi = FEEDBACK_DECAY
        decay = lo + (hi - lo) * min(1.0, s)
        trail = _rotate(self._feedback, FEEDBACK_TURN, FEEDBACK_ZOOM).astype(np.float32) * decay
        out = np.maximum(out, trail.round().astype(np.uint8))
        self._feedback = out
        return out

    def __call__(self, frame: np.ndarray, cue: dict, i: int) -> np.ndarray:
        gain, zoom, shift_px, hue = 0.0, 1.0, 0, 0
        mono = invert = mirror = split = turn = pixel = feedback = 0.0
        w = frame.shape[1]
        tracing = trace.active()
        applied = []
        for e in cue["effects"]:
            if e["type"] in STEP_TYPES:
                v = self.latched(e["driver"], i, cue)
            else:
                v = self.value(e["driver"], i, cue)
            s = v * float(e["amount"])
            if tracing:
                applied.append(
                    {
                        "type": e["type"],
                        "driver": e["driver"],
                        "driver_value": v,
                        "amount": e["amount"],
                        "strength": s,
                    }
                )
            t = e["type"]
            if t == "brightness":
                gain += s
            elif t == "zoom":
                zoom *= 1 + ZOOM_MAX * s
            elif t == "rgb_shift":
                shift_px += int(round(RGB_SHIFT_MAX * w * s))
            elif t == "hue_shift":
                hue += int(round(HUE_SHIFT_MAX * s))
            elif t == "strobe":
                self._strobe(e, i)
            elif t == "mono":
                mono = max(mono, s)
            elif t == "invert":
                invert = max(invert, s)
            elif t == "mirror":
                mirror = max(mirror, s)
            elif t == "split":
                split = max(split, s)
            elif t == "rotate":
                turn += ROTATE_MAX * s
            elif t == "pixelate":
                pixel = max(pixel, s)
            elif t == "feedback":
                feedback = max(feedback, s)
        n_split = split_count(split)
        out = _split(frame, n_split)
        out = _mirror(out, mirror)
        out = _rotate(out, turn)
        out = _zoom(out, zoom)
        out = _pixelate(out, pixel)
        out = _rgb_shift(out, shift_px)
        out = _hue_shift(out, hue)
        out = _mono(out, mono)
        inverted = invert >= INVERT_AT
        if inverted:
            out = 255 - out
        if gain > 0:
            out = np.clip(out.astype(np.float32) * (1 + gain), 0, 255).astype(np.uint8)
        out = self._apply_feedback(out, feedback)
        out = _toward_white(out, self._strobe_alpha)
        if tracing:
            trace.note(
                effects=applied,
                applied={
                    "brightness_gain": gain,
                    "zoom": zoom,
                    "rgb_shift_px": shift_px,
                    "hue_shift": hue,
                    "mono": mono,
                    "inverted": inverted,
                    "mirror": mirror,
                    "split": n_split,
                    "rotate_deg": turn,
                    "pixelate": pixel,
                    "feedback": feedback,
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


def bar_phase(cue_phase: float, n_bars: int) -> float:
    """cue の中の進み (0〜1) から、小節の中の進み (0〜1)。cue の小節は同じ長さと見なす。"""
    x = cue_phase * max(1, n_bars)
    return float(x - np.floor(x + 1e-9)) if x < n_bars else 0.0


def beat_heads(curves: dict) -> np.ndarray:
    """curves.json の beats (拍の頭のフレームが 1) から、拍の頭のフレーム番号の並び。"""
    return np.flatnonzero(np.asarray(curves.get("beats", []), dtype=np.float64) > 0.5)


def last_head(heads: np.ndarray, i: int) -> int:
    """フレーム i の直前 (i を含む) の拍の頭。最初の拍より前なら 0。"""
    k = int(np.searchsorted(heads, i, side="right")) - 1
    return int(heads[k]) if k >= 0 else 0


def peak_near(series, head: int) -> float:
    """拍の頭 head の前後 LATCH_WINDOW フレームの最大。"""
    lo = max(0, head - LATCH_WINDOW)
    hi = min(len(series), head + LATCH_WINDOW + 1)
    return float(max(series[lo:hi])) if hi > lo else float(series[-1])


def _bar_frame_from_curves(curves: dict, fps: int):
    """curves.json の downbeats (小節の頭のフレームが 1) の間隔から、小節の始まりのフレームを
    見積もる。"""
    heads = np.flatnonzero(np.asarray(curves.get("downbeats", []), dtype=np.float64) > 0.5)
    bar = float(np.median(np.diff(heads))) if len(heads) > 1 else 2.0 * fps
    offset = float(curves.get("bar_offset_sec", 0.0)) * fps

    def bar_frame(b: int) -> int:
        return 0 if b == 0 else int(round(offset + b * bar))

    return bar_frame
