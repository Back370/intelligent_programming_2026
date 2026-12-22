"""④ 軽量版ルール評価 (EVL-02): 映像を作らずに、ルール評価の点数を推定する。

学習中に使う (docs/architecture.md §6.2「学習中の評価」)。キューシート・素材カタログ・curves.json
から、映像の特徴 (明るさ・変化・動き・色・点滅) をフレームごとに見積もり、本物のルール評価
(rule_eval.py) と同じ evaluate() で採点する。指標の定義を 2 か所に書かないため、見積もるのは
映像の特徴だけにする。

見積もり方:
- 素材 (表があるとき): 素材を 1 フレームずつ測った表 (src/eval/clip_profiles.py) を、レンダラと
  同じ時刻の対応 (素材が変わると頭から、出力 1 フレームに 速さ × 曲の BPM ÷ 素材の BPM 進む、
  最後まで来たら頭に戻る) で引く。ループの中の明るさや動きの揺れが、本物と同じく小節ごとの
  映像の強さを揺らす。色は素材全体の色のヒストグラムの平均。split・mirror・pixelate がかかって
  いる間は、動きと変化に本物の映像との比から決めた倍率 (STAGE_MOTION / STAGE_CHANGE) を掛ける
- 素材 (表がないとき): カタログの brightness と、motion / change の順位から戻した動き・変化の大きさ
  (素材カタログを測ったときの分布の表 FLOW_BY_RANK / CHANGE_BY_RANK)。再生の速さに合わせて
  増減させる。change のない素材は、動きと明るさから変化を見積もる。素材の中の細かな変化は、
  素材ごとに決まった乱数で揺らす (本物の映像の、拍と関係ない変化の山の代わり)
- 加工 (src/render/effects.py と同じ式): brightness は明るさ、zoom と rotate は動きと変化、
  strobe は白に近づける、invert は明るさを反転する。split・mirror・pixelate・invert は
  レンダラと同じく拍の頭で段階を決め、段階が切り替わるフレームに変化を足す
  (mono と feedback は見積もらない)
- 切替: 切替の間は前後の素材の特徴を混ぜる。cut は大きな変化を 1 フレーム足し、crossfade と wipe
  はその変化を切替の間に分けて足す。glitch は帯をずらすので、切替の間ずっと変化を足す
- 色 (表がないとき): 素材のカテゴリと明るさの段階で決まる 32 の箱 (本物は色相 8 × 明るさ 4)
- 点滅: 見積もった明るさの変化を visual.py と同じ数え方で数え、レンダラの点滅のガードと同じく
  1 秒 2 回までにする

本物とのずれ (2026-12-21、実曲 4 曲の 138 案): total の差の絶対値の平均は、表なしで 0.074、
表ありで 0.019。同じ曲の案どうしの順位の一致は 76% → 85%。

使い方:
    lite = LiteEvaluator(curves, catalog, load_profiles())   # 表がなければ load_profiles() は None
    score = lite(cue_sheet_or_envelope)   # score.json のルール部分と同じ形
    lite.total(cue_sheet)                 # 点数 (門番を通らなければ 0)
"""

from __future__ import annotations

import zlib

import numpy as np

from src.eval import rule_eval as R
from src.eval import visual
from src.eval.clip_profiles import MAX_JUMP
from src.render.effects import (
    GUARD_MAX_FLASHES,
    INVERT_AT,
    LATCH_WINDOW,
    PIXELATE_MAX,
    RENDER_DRIVERS,
    ROTATE_MAX,
    STEP_TYPES,
    STROBE_DECAY,
    STROBE_MIN_GAP_SEC,
    STROBE_TRIGGER,
    ZOOM_MAX,
    bar_phase,
    beat_heads,
    split_count,
)
from src.render.render import WIDTH, Timing, hits_of, segments

FPS = R.FPS
CATEGORIES = (
    "tunnel",
    "kaleidoscope",
    "geometric",
    "laser",
    "circle",
    "glitch",
    "particles",
    "strobe",
)
"""色の箱を決める並び (src/policy/actions.py の CATEGORIES と同じ)。"""

RANKS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
FLOW_BY_RANK = (
    0.0009,
    0.0034,
    0.0049,
    0.0061,
    0.0075,
    0.0086,
    0.0103,
    0.0122,
    0.0144,
    0.0183,
    0.0325,
)
"""motion の順位ごとの、等速で再生したときの出力 1 フレームあたりの動き (オプティカルフロー、
幅に対する割合)。素材カタログ 127 本を測った値 (data/catalog_features.json) のパーセンタイル。
カタログの素材を入れ替えたら作り直す。"""
CHANGE_BY_RANK = (
    0.0051,
    0.0259,
    0.0386,
    0.0518,
    0.0569,
    0.0655,
    0.0729,
    0.0779,
    0.0884,
    0.11,
    0.1468,
)
"""change の順位ごとの、等速で再生したときの出力 1 フレームあたりの輝度の差の平均。同じく。"""
CHANGE_FIT = (0.636, 0.646, 0.31)
"""change のない素材 (古いカタログ) の見積もり: 変化 ≈ exp(a) × 動き^b × 明るさ^c。
素材カタログ 127 本に当てはめた値 (対数で R² 0.53)。"""
CHANGE_SPEED_POWER = 0.7
"""フレーム間の差の、再生の速さによる倍率。等速より遅いとレンダラは同じ絵を何フレームか続けるので
平均は速さに比例する。速いとフレームを飛ばすが、差は速さほどには増えない (速さ^0.7 とする)。"""
JITTER = 0.35
"""素材の中の細かな変化の揺れの大きさ (変化に対する割合)。"""
CUT_CHANGE = 0.2
"""cut で素材が変わるフレームの、フレーム間の差。"""
GLITCH_CHANGE = 0.09
"""glitch の切替の間に足すフレーム間の差 (帯の 3 割を毎フレーム左右にずらす分)。"""
ZOOM_CHANGE = 0.5
ZOOM_FLOW = 0.15
"""拡大率の変化 1 に対する、フレーム間の差と動き (幅に対する割合)。"""
ROTATE_FLOW = 0.004
"""回す角度の変化 1 度に対する動き (幅に対する割合。中心から幅の 1/4 の点が動く距離)。"""
STEP_CHANGE = 0.12
"""split・mirror・pixelate・invert の段階が切り替わるフレームの、フレーム間の差。
絵の並びが変わるので cut (CUT_CHANGE) に近いが、色や明るさは同じなので少し小さくする。"""
STAGE_MOTION = {
    "split": (1.0, 0.71, 0.57, 0.47),
    "mirror": (1.0, 0.96, 0.89),
    "pixelate": (1.0, 1.0),
}
STAGE_CHANGE = {
    "split": (1.0, 0.89, 0.87, 0.82),
    "mirror": (1.0, 0.97, 1.03),
    "pixelate": (1.0, 0.74),
}
"""split (分割数 1〜4)・mirror (段階 0〜2)・pixelate (なし・あり) がかかっている間の、素材の動きと
変化の倍率。split は絵を縮めて並べるので動きが分割数とともに小さくなり、pixelate は細かな変化を
消す。実曲 4 曲 × ランダム方策 3 案 (58,356 フレーム) の本物の映像との比を、段階ごとの倍率の積として
対数で当てはめた (2026-12-21)。"""
BRIGHT_SPOT = 1.5
"""点滅を数えるときの、明るい側のブロックの明るさ (平均の何倍か)。明るさの加工は掛け算なので、
明るいブロックほど大きく変わる。"""


def _interp_rank(rank: float, table: tuple[float, ...]) -> float:
    return float(np.interp(rank, RANKS, table))


def _clip_change(clip: dict) -> float:
    if "change" in clip:
        return _interp_rank(clip["change"], CHANGE_BY_RANK)
    a, b, c = CHANGE_FIT
    flow = _interp_rank(clip["motion"], FLOW_BY_RANK)
    return float(np.exp(a) * flow**b * max(clip["brightness"], 0.01) ** c)


def _color_box(clip: dict) -> int:
    cat = CATEGORIES.index(clip["category"]) if clip["category"] in CATEGORIES else 0
    level = min(3, int(clip["brightness"] * 4))
    return cat * 4 + level


def _window_max(series: np.ndarray, half: int) -> np.ndarray:
    """各フレームの前後 half フレームの最大 (effects.peak_near と同じ)。"""
    padded = np.pad(series, half, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    return windows.max(axis=1)


def _jitter(clip_id: str, n: int) -> np.ndarray:
    """素材ごとに決まった、平均 1 の揺れ。"""
    rng = np.random.default_rng(zlib.crc32(clip_id.encode()))
    return np.clip(1 + JITTER * rng.standard_normal(n), 0, None)


def _stage_factor(stages: np.ndarray, table: dict[str, tuple[float, ...]]) -> np.ndarray:
    """フレームごとの段階 (split の分割数・mirror の段階・pixelate の有無) の倍率の積。"""
    split = np.asarray(table["split"])[np.clip(stages[0], 1, len(table["split"])) - 1]
    mirror = np.asarray(table["mirror"])[stages[1]]
    pixel = np.asarray(table["pixelate"])[stages[2]]
    return split * mirror * pixel


def _guard(flashes: np.ndarray) -> np.ndarray:
    """レンダラの点滅のガードと同じく、直前 1 秒に GUARD_MAX_FLASHES 回あれば次の点滅を消す。"""
    out = np.zeros_like(flashes)
    kept: list[int] = []
    for i in np.nonzero(flashes)[0]:
        kept = [k for k in kept if k > i - FPS]
        if len(kept) < GUARD_MAX_FLASHES:
            out[i] = 1
            kept.append(i)
    return out


class LiteEvaluator:
    """1 曲ぶんの curves.json と素材カタログを持ち、キューシートを数ミリ秒で採点する。"""

    def __init__(
        self,
        curves: dict,
        catalog: list | dict,
        profiles: dict[str, dict[str, np.ndarray]] | None = None,
    ) -> None:
        """profiles は src/eval/clip_profiles.py の表 (load_profiles())。表にある素材は、
        素材のフレームごとの値で見積もる。None か表にない素材は、カタログの値で見積もる。"""
        self.curves = curves
        self.profiles = profiles or {}
        self.n = int(curves["n_frames"])
        self.drivers = {
            k: np.asarray(curves[k], dtype=np.float64)
            for k in ("kick", "snare", "hihat", "low", "mid", "high", "rms", "beat_phase")
        }
        self.heads = beat_heads(curves)
        self.peaks = {k: _window_max(v, LATCH_WINDOW) for k, v in self.drivers.items()}
        clips = catalog["clips"] if isinstance(catalog, dict) else catalog
        self.clips = {c["id"]: c for c in clips}

    # ── 映像の特徴の見積もり ─────────────────────────────────

    def _clip_features(self, clip: dict, cue: dict, bpm: float, pos: float, n: int):
        """素材を pos から n フレーム流したときの、フレームごとの明るさ・動き・変化と色の平均。
        返す最後の値は、流し終えたときの素材の中の位置。"""
        prof = self.profiles.get(clip["id"])
        if prof is None:  # カタログの値で見積もる (素材の中の揺れは乱数で代わりにする)
            step = cue["speed"] * bpm / clip["native_bpm"]
            box = np.zeros(32, dtype=np.float32)
            box[_color_box(clip)] = 1
            flow = _interp_rank(clip["motion"], FLOW_BY_RANK) * step
            diff = _clip_change(clip) * (step if step <= 1 else step**CHANGE_SPEED_POWER)
            return (
                np.full(n, float(clip["brightness"])),
                np.full(n, flow),
                diff * _jitter(cue["clip"], n),
                box,
                pos + step * n,
            )
        # レンダラ (render.ClipLibrary) と同じく、出力 1 フレームごとに step フレーム進み、
        # 素材の最後まで来たら頭に戻る。進んだフレーム数だけ跳んだ 2 枚の差を表から引く
        bright = prof["bright"]
        size = len(bright)
        step = cue["speed"] * (bpm / clip["native_bpm"]) * float(prof["fps"]) / FPS
        at = pos + step * np.arange(n)
        idx = np.floor(at).astype(np.int64)
        before = np.floor(at - step).astype(np.int64)
        jump = idx - before
        if pos == 0.0:
            jump[0] = 0  # 素材の頭 (直前は別の素材。切替の変化は呼ぶ側で足す)
        k = np.clip(jump, 1, MAX_JUMP) - 1
        scale = np.where(jump > MAX_JUMP, jump / MAX_JUMP, 1.0) * (jump > 0)
        src = before % size
        return (
            bright[idx % size].astype(np.float64),
            prof["motion"][k, src] * scale,
            prof["change"][k, src] * scale,
            prof["hist"],
            pos + step * n,
        )

    def _driver(self, e: dict, cue: dict, lo: int, hi: int) -> np.ndarray:
        """区間 [lo, hi) の driver の値。段階で変わる加工は、レンダラと同じく直前の拍の頭
        (cue の頭より前なら cue の頭) の値を次の拍まで保つ。"""
        name = e["driver"]
        frames = np.arange(lo, hi)
        if e["type"] in STEP_TYPES:
            k = np.searchsorted(self.heads, frames, side="right") - 1
            heads = np.where(k >= 0, self.heads[np.maximum(k, 0)], 0) if len(self.heads) else 0
            frames = np.maximum(heads, lo)
            if name not in RENDER_DRIVERS:
                return self.peaks[name][frames]
        if name == "const":
            return np.ones(hi - lo)
        if name in RENDER_DRIVERS:
            phase = (frames - lo) / (hi - lo)
            if name == "cue_phase":
                return phase
            n_bars = cue.get("n_bars", 1)
            return np.array([bar_phase(float(x), n_bars) for x in phase])
        return self.drivers[name][lo:hi]

    def _effects(self, cue: dict, lo: int, hi: int):
        """区間 [lo, hi) の加工の強さ: 明るさの倍率・拡大率・回す角度・段階の切り替わり・
        反転するフレーム・strobe が光るフレーム。"""
        n = hi - lo
        gain = np.zeros(n)
        zoom = np.ones(n)
        turn = np.zeros(n)
        levels = {t: np.zeros(n) for t in ("split", "mirror", "pixelate", "invert")}
        strobes: list[tuple[int, float]] = []
        for e in cue["effects"]:
            s = self._driver(e, cue, lo, hi) * float(e["amount"])
            t = e["type"]
            if t == "brightness":
                gain += s
            elif t == "zoom":
                zoom *= 1 + ZOOM_MAX * s
            elif t == "rotate":
                turn += ROTATE_MAX * s
            elif t in levels:
                levels[t] = np.maximum(levels[t], s)
            elif t == "strobe" and e["driver"] in self.drivers:
                d = self.drivers[e["driver"]]
                prev = np.concatenate([d[max(0, lo - 1) : lo], d[lo : hi - 1]])
                if lo == 0:
                    prev = np.concatenate([d[:1], d[: hi - 1]])
                rising = np.nonzero((d[lo:hi] >= STROBE_TRIGGER) & (prev < STROBE_TRIGGER))[0]
                strobes += [(lo + int(i), float(e["amount"])) for i in rising]
        inverted = levels["invert"] >= INVERT_AT
        stage = np.stack(
            [
                [split_count(v) for v in levels["split"]],
                np.where(levels["mirror"] >= 0.5, 2, levels["mirror"] >= 0.25),
                np.round(PIXELATE_MAX * WIDTH * levels["pixelate"]) >= 2,
                inverted,
            ]
        ).astype(np.int64)
        steps = np.zeros(n)
        steps[1:] = (np.diff(stage, axis=1) != 0).any(axis=0)
        return gain, zoom, turn, steps, inverted, strobes, stage[:3]

    def features(self, sheet: dict) -> R.VideoFeatures:
        """キューシートから、映像の特徴 (rule_eval.VideoFeatures) を見積もる。"""
        n = self.n
        g = sheet["global"]
        timing = Timing(
            n, g["bpm"], g["bar_sec"], self.curves["bar_offset_sec"], hits_of(self.curves)
        )
        base_b = np.zeros(n)
        motion = np.zeros(n)
        change = np.zeros(n)
        hist = np.zeros((n, 32), dtype=np.float32)
        gain = np.zeros(n)
        zoom = np.ones(n)
        turn = np.zeros(n)
        steps = np.zeros(n)
        inverted = np.zeros(n, dtype=bool)
        stages = np.zeros((3, n), dtype=np.int64)  # split の分割数・mirror の段階・pixelate の有無
        stages[0] = 1
        measured = np.zeros(n, dtype=bool)  # 表 (clip_profiles) から引いた素材のフレーム
        strobes: list[tuple[int, float]] = []
        prev = None  # 前の素材の (明るさ, 動き, 変化, 色) の平均
        pos = 0.0  # 素材の中の位置 (レンダラと同じく、素材が変わると頭から)
        for seg in segments(sheet, timing):
            lo, hi = seg.start, seg.end
            if hi <= lo:
                continue
            cue = seg.cue
            clip = self.clips[cue["clip"]]
            if seg.changes_clip:
                pos = 0.0
            seg_b, seg_m, seg_c, seg_h, pos = self._clip_features(clip, cue, g["bpm"], pos, hi - lo)
            cur = (float(seg_b.mean()), float(seg_m.mean()), float(seg_c.mean()), seg_h)
            measured[lo:hi] = clip["id"] in self.profiles
            base_b[lo:hi] = seg_b
            motion[lo:hi] = seg_m
            change[lo:hi] = seg_c
            hist[lo:hi] = seg_h
            if seg.changes_clip and prev is not None:
                t = seg.transition_frames
                if t > 0:  # 前の素材と混ぜる
                    p = (np.arange(t) + 1) / (t + 1)
                    base_b[lo : lo + t] = (1 - p) * prev[0] + p * seg_b[:t]
                    motion[lo : lo + t] = (1 - p) * prev[1] + p * seg_m[:t]
                    q = p[:, None].astype(np.float32)
                    hist[lo : lo + t] = q * seg_h + (1 - q) * prev[3]
                    change[lo : lo + t] += (1 - p) * prev[2] + p * cur[2] - cur[2]
                    if cue["transition"]["type"] == "glitch":
                        change[lo : lo + t] += GLITCH_CHANGE
                    else:
                        change[lo : lo + t] += CUT_CHANGE / t
                else:
                    change[lo] = max(change[lo], CUT_CHANGE)
            prev = cur
            eg, ez, et, est, ei, es, stg = self._effects(cue, lo, hi)
            stages[:, lo:hi] = stg
            gain[lo:hi] = eg
            zoom[lo:hi] = ez
            turn[lo:hi] = et
            steps[lo:hi] = est
            inverted[lo:hi] = ei
            strobes += es

        # split・mirror・pixelate がかかっている間は、絵が縮んだり半分が写しになったりして、
        # 素材の動きと変化が小さく見える。表から引いた素材だけに掛ける (カタログの値からの
        # 見積もりは、加工を含む本物の映像に合わせて表 FLOW_BY_RANK などを決めてあるため)
        motion = motion * np.where(measured, _stage_factor(stages, STAGE_MOTION), 1.0)
        change = change * np.where(measured, _stage_factor(stages, STAGE_CHANGE), 1.0)

        # strobe: 立ち上がりで白に近づけ、1 フレームごとに STROBE_DECAY 倍にする (最小の間隔あり)
        white = np.zeros(n)
        last = -(10**9)
        for i, amount in sorted(strobes):
            if i - last >= STROBE_MIN_GAP_SEC * FPS:
                k = np.arange(i, min(n, i + 8))
                white[k] = np.maximum(white[k], amount * STROBE_DECAY ** (k - i))
                last = i
        lit = np.where(inverted, 1 - base_b, base_b)
        bright = np.clip(lit * (1 + gain), 0, 1)
        bright = bright + (1 - bright) * white
        dz = np.abs(np.diff(zoom, prepend=zoom[:1]))
        dt = np.abs(np.diff(turn, prepend=turn[:1]))
        motion = motion + ZOOM_FLOW * dz + ROTATE_FLOW * dt
        change = (
            change
            + np.abs(np.diff(bright, prepend=bright[:1]))
            + ZOOM_CHANGE * dz * base_b
            + STEP_CHANGE * steps
        )

        # 点滅: 明るい側のブロックの明るさで、visual.py と同じ数え方をする
        spot = np.clip(BRIGHT_SPOT * lit * (1 + gain), 0, 1)
        spot = spot + (1 - spot) * white
        lum = np.broadcast_to(spot[:, None, None], (n, *visual.FLASH_GRID))
        flashes = _guard(visual.flash_frames(visual.transitions(lum)))
        return R.VideoFeatures(
            bright=bright,
            change=change,
            motion=motion,
            cuts=np.zeros(n, dtype=np.int8),
            hist=hist,
            flashes=flashes,
        )

    # ── 採点 ─────────────────────────────────────────────

    def __call__(self, doc: dict, structure_errors: list[str] | None = None) -> dict:
        """キューシートか cue.json (cue-envelope-2) を採点する。score.json のルール部分と同じ形。"""
        if "cue_sheet" in doc:
            envelope = doc
        else:
            envelope = {
                "song_id": self.curves["song_id"],
                "run_id": "00000000-000000-0000",
                "cue_sheet": doc,
            }
        video = self.features(envelope["cue_sheet"])
        return R.evaluate(video, self.curves, envelope, structure_errors)

    def total(self, doc: dict) -> float:
        """点数 (門番を通らなければ 0)。環境のエピソードの終わりの報酬に使える。"""
        score = self(doc)
        return score["total"] if score["hard_ok"] else 0.0
