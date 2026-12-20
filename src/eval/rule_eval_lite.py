"""④ 軽量版ルール評価 (EVL-02): 映像を作らずに、ルール評価の点数を推定する。

学習中に使う (docs/architecture.md §6.2「学習中の評価」)。キューシート・素材カタログ・curves.json
から、映像の特徴 (明るさ・変化・動き・色・点滅) をフレームごとに見積もり、本物のルール評価
(rule_eval.py) と同じ evaluate() で採点する。指標の定義を 2 か所に書かないため、見積もるのは
映像の特徴だけにする。

見積もり方:
- 素材: カタログの brightness と、motion / change の順位から戻した動き・変化の大きさ (素材カタログを
  測ったときの分布の表 FLOW_BY_RANK / CHANGE_BY_RANK)。再生の速さに合わせて増減させる。
  change のない素材は、動きと明るさから変化を見積もる
- 素材の中の細かな変化: 素材ごとに決まった乱数で揺らす (本物の映像の、拍と関係ない変化の山の代わり)
- 加工 (src/render/effects.py と同じ式): brightness は明るさ、zoom は動きと変化、
  strobe は白に近づける
- 切替: 切替の間は前後の素材の特徴を混ぜる。cut は大きな変化を 1 フレーム足し、crossfade と wipe
  はその変化を切替の間に分けて足す。glitch は帯をずらすので、切替の間ずっと変化を足す
- 色: 素材のカテゴリと明るさの段階で決まる 32 の箱 (本物は色相 8 × 明るさ 4)
- 点滅: 見積もった明るさの変化を visual.py と同じ数え方で数え、レンダラの点滅のガードと同じく
  1 秒 2 回までにする

使い方:
    lite = LiteEvaluator(curves, catalog)
    score = lite(cue_sheet_or_envelope)   # score.json のルール部分と同じ形
    lite.total(cue_sheet)                 # 点数 (門番を通らなければ 0)
"""

from __future__ import annotations

import zlib

import numpy as np

from src.eval import rule_eval as R
from src.eval import visual
from src.render.effects import (
    GUARD_MAX_FLASHES,
    STROBE_DECAY,
    STROBE_MIN_GAP_SEC,
    STROBE_TRIGGER,
    ZOOM_MAX,
)
from src.render.render import Timing, segments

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


def _jitter(clip_id: str, n: int) -> np.ndarray:
    """素材ごとに決まった、平均 1 の揺れ。"""
    rng = np.random.default_rng(zlib.crc32(clip_id.encode()))
    return np.clip(1 + JITTER * rng.standard_normal(n), 0, None)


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

    def __init__(self, curves: dict, catalog: list | dict) -> None:
        self.curves = curves
        self.n = int(curves["n_frames"])
        self.drivers = {
            k: np.asarray(curves[k], dtype=np.float64)
            for k in ("kick", "snare", "hihat", "low", "mid", "high", "rms", "beat_phase")
        }
        clips = catalog["clips"] if isinstance(catalog, dict) else catalog
        self.clips = {c["id"]: c for c in clips}

    # ── 映像の特徴の見積もり ─────────────────────────────────

    def _effects(self, effects: list[dict], lo: int, hi: int):
        """区間 [lo, hi) の加工の強さ: 明るさの倍率・拡大率・strobe が光るフレーム。"""
        gain = np.zeros(hi - lo)
        zoom = np.ones(hi - lo)
        strobes: list[tuple[int, float]] = []
        for e in effects:
            d = self.drivers[e["driver"]]
            s = d[lo:hi] * float(e["amount"])
            if e["type"] == "brightness":
                gain += s
            elif e["type"] == "zoom":
                zoom *= 1 + ZOOM_MAX * s
            elif e["type"] == "strobe":
                prev = np.concatenate([d[max(0, lo - 1) : lo], d[lo : hi - 1]])
                if lo == 0:
                    prev = np.concatenate([d[:1], d[: hi - 1]])
                rising = np.nonzero((d[lo:hi] >= STROBE_TRIGGER) & (prev < STROBE_TRIGGER))[0]
                strobes += [(lo + int(i), float(e["amount"])) for i in rising]
        return gain, zoom, strobes

    def features(self, sheet: dict) -> R.VideoFeatures:
        """キューシートから、映像の特徴 (rule_eval.VideoFeatures) を見積もる。"""
        n = self.n
        g = sheet["global"]
        timing = Timing(n, g["bpm"], g["bar_sec"], self.curves["bar_offset_sec"])
        base_b = np.zeros(n)
        motion = np.zeros(n)
        change = np.zeros(n)
        hist = np.zeros((n, 32), dtype=np.float32)
        gain = np.zeros(n)
        zoom = np.ones(n)
        strobes: list[tuple[int, float]] = []
        prev = None  # (明るさ, 動き, 変化, 色の箱)
        for seg in segments(sheet, timing):
            lo, hi = seg.start, seg.end
            if hi <= lo:
                continue
            cue = seg.cue
            clip = self.clips[cue["clip"]]
            step = cue["speed"] * g["bpm"] / clip["native_bpm"]
            cur = (
                clip["brightness"],
                _interp_rank(clip["motion"], FLOW_BY_RANK) * step,
                _clip_change(clip) * (step if step <= 1 else step**CHANGE_SPEED_POWER),
                _color_box(clip),
            )
            base_b[lo:hi] = cur[0]
            motion[lo:hi] = cur[1]
            change[lo:hi] = cur[2] * _jitter(cue["clip"], hi - lo)
            hist[lo:hi, cur[3]] = 1
            if seg.changes_clip and prev is not None:
                t = seg.transition_frames
                if t > 0:  # 前の素材と混ぜる
                    p = (np.arange(t) + 1) / (t + 1)
                    base_b[lo : lo + t] = (1 - p) * prev[0] + p * cur[0]
                    motion[lo : lo + t] = (1 - p) * prev[1] + p * cur[1]
                    hist[lo : lo + t] *= p[:, None].astype(np.float32)
                    hist[lo : lo + t, prev[3]] += (1 - p).astype(np.float32)
                    change[lo : lo + t] += (1 - p) * prev[2] + p * cur[2] - cur[2]
                    if cue["transition"]["type"] == "glitch":
                        change[lo : lo + t] += GLITCH_CHANGE
                    else:
                        change[lo : lo + t] += CUT_CHANGE / t
                else:
                    change[lo] = max(change[lo], CUT_CHANGE)
            prev = cur
            eg, ez, es = self._effects(cue["effects"], lo, hi)
            gain[lo:hi] = eg
            zoom[lo:hi] = ez
            strobes += es

        # strobe: 立ち上がりで白に近づけ、1 フレームごとに STROBE_DECAY 倍にする (最小の間隔あり)
        white = np.zeros(n)
        last = -(10**9)
        for i, amount in sorted(strobes):
            if i - last >= STROBE_MIN_GAP_SEC * FPS:
                k = np.arange(i, min(n, i + 8))
                white[k] = np.maximum(white[k], amount * STROBE_DECAY ** (k - i))
                last = i
        bright = np.clip(base_b * (1 + gain), 0, 1)
        bright = bright + (1 - bright) * white
        dz = np.abs(np.diff(zoom, prepend=zoom[:1]))
        motion = motion + ZOOM_FLOW * dz
        change = change + np.abs(np.diff(bright, prepend=bright[:1])) + ZOOM_CHANGE * dz * base_b

        # 点滅: 明るい側のブロックの明るさで、visual.py と同じ数え方をする
        spot = np.clip(BRIGHT_SPOT * base_b * (1 + gain), 0, 1)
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
