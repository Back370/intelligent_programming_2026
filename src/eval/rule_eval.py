"""④ ルール評価 (EVL-01): 映像と curves.json を時間軸で突き合わせて採点する。

docs/architecture.md §6.1、docs/data_model.md §4。score.json (score-2) のルール部分を書く。
B さんの既存の rule_eval.py が手元になかったため、Notion「パラメータ」§6 の指標・重み・
合格ラインと、テスト動画 5 本の判定 (docs/testing.md §3) を仕様として作り直した。

映像は M5GO に送るのと同じ JPEG (frames.json) を 160×120 に縮小し、毎フレーム次を測る。
- 明るさ (平均輝度)・変化 (前のフレームとの差)・動き (オプティカルフロー)
- 絵の構造の変化 (明るさをそろえた絵どうしの相関の低さ。素材の切替を見つける。明滅では上がらない)
- 色 (色相と明るさのヒストグラム。区間どうしの見た目の差に使う)
- 点滅 (src/eval/visual.py)

指標と重み (docs/data_model.md §4 に詳しく書く):
- arc (0.30): 小節ごとの曲のエネルギーと映像の強さの順位相関 (負は 0)
- sync (0.25): 盛り上がる区間で、映像の変化の山と拍・キックの一致 (F1) と、
  kick / snare / rms への反応の相関の平均。全体の遅れが 1 フレームを超えると減点
- variety (0.15): 隣の区間との見た目の差 (0.6) + 区間の中で曲の盛り上がり・静まりに
  映像が追従しているか (0.4)
- calm (0.15): 1 小節あたりの切替回数が 0.5 + 2.0 × 相対エネルギー を超えた分を減点
- exposure (0.15): 平均輝度が 0.05 未満か 0.95 超のフレームの割合を 1 から引いた値

門番: 点滅が 1 秒 3 回を超える、または cue.json が構成の検査 (validate_cue.py) を通らない
→ hard_ok = false。合格: 門番を通過 かつ total ≥ 0.65 かつ 各指標 ≥ 0.40。

使い方:
    python -m src.eval.rule_eval data/<song_id>/<run_id>/ --curves data/<song_id>/curves.json
    → data/<song_id>/<run_id>/score.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.eval import visual
from src.extract.check import schema_errors
from src.render.render import Timing, cue_starts, hits_of

SCORING_VERSION = "w-v2"
WEIGHTS = {"arc": 0.30, "sync": 0.25, "variety": 0.15, "calm": 0.15, "exposure": 0.15}
PASS_TOTAL = 0.65
PASS_EACH = 0.40
FPS = 30
ANALYSIS_SIZE = visual.ANALYSIS_SIZE

LOUD_ENERGY = 0.5
"""sync を測る「盛り上がる区間」の相対エネルギー。"""
SYNC_TARGET = 0.70
HIT_TOL = 1
"""映像の変化の山が拍に乗っているとみなすずれ (フレーム)。"""
KICK_HIT = 0.5
"""キックの強さがこの値以上で山になっているフレームを、キックの打点とする。"""
LAG_FREE_MS = 1000 / FPS
LAG_ZERO_MS = 150.0
"""全体の遅れが LAG_FREE_MS を超えると減らし始め、LAG_ZERO_MS で sync を 0 にする。"""
MAX_LAG_FRAMES = 6
LAG_MIN_CORR = 0.2
"""ずれを変えたときの相関の最大がこれ未満なら、キックに反応していないとみなし、遅れを 0 とする。"""
CUT_BASE, CUT_PER_ENERGY = 0.5, 2.0
"""1 小節あたりの切替回数の許容 = CUT_BASE + CUT_PER_ENERGY × 小節の相対エネルギー。"""
CALM_SPAN = (1, 2)
"""切替回数は、その小節の前 1 小節から後ろ 2 小節までの 4 小節の平均で数える
(2 小節や 4 小節ごとに 1 回の切替が、その小節だけで許容を超えないように)。"""
CUT_LOCAL_STRUCT = 0.2
"""絵の構造の変化が、前後 CUT_RADIUS フレームの中央値をこれだけ超えたら切替の候補。"""
CUT_HIST = 0.4
"""前後 CUT_WINDOW フレームの色のヒストグラムの差 (0〜1) がこれを超えたら切替の候補。"""
CUT_RADIUS, CUT_WINDOW, CUT_MERGE = 7, 4, 3
"""両方の候補になったフレームを切替とする。CUT_MERGE フレーム以内に続く候補は 1 回と数える。
動きの速い素材は毎フレーム構造が大きく変わるので、構造の変化だけでは切替と見分けられない
(実際のレンダ 4 本で、ハードカット 13/13 を検出、誤検出 0)。クロスフェードなどゆっくりした切替は
映像からは見えないので、cue.json の切替と合わせて数える。"""
DARK, BRIGHT = 0.05, 0.95
INTENSITY_SCALE = {"motion": 0.018, "change": 0.08}
"""映像の強さの目盛り。素材カタログの 95 パーセンタイルの動き (幅の 1.8%/フレーム) を 1 とする。"""
VARIETY_REF = 0.35
"""隣の区間の見た目の差がこれ以上なら variety の前半は満点。"""


# ── 映像の特徴 ──────────────────────────────────────────────


@dataclass
class VideoFeatures:
    bright: np.ndarray
    change: np.ndarray
    motion: np.ndarray
    cuts: np.ndarray
    """フレームごとの、映像から見つけたハードカット (0/1)。素材の中のカットも含む。"""
    hist: np.ndarray
    """フレームごとの色のヒストグラム (色相 8 × 明るさ 4、和が 1)。"""
    flashes: np.ndarray

    @property
    def n(self) -> int:
        return len(self.bright)

    @property
    def intensity(self) -> np.ndarray:
        """映像の強さ (動き・変化・明るさの平均、0〜1)。"""
        m = np.clip(self.motion / INTENSITY_SCALE["motion"], 0, 1)
        c = np.clip(self.change / INTENSITY_SCALE["change"], 0, 1)
        return (m + c + np.clip(self.bright, 0, 1)) / 3

    @property
    def pulse(self) -> np.ndarray:
        """映像の変化の勢い (明るくなる量 + 変化)。拍との同期を測るのに使う。"""
        rise = np.maximum(0.0, np.diff(self.bright, prepend=self.bright[:1]))
        return rise / 0.05 + self.change / INTENSITY_SCALE["change"]


def measure_video(frames: np.ndarray) -> VideoFeatures:
    """(フレーム数, 高さ, 幅, 3) の RGB から特徴を測る。大きさが違えば 160×120 にする。"""
    import cv2

    if frames.shape[1:3] != (ANALYSIS_SIZE[1], ANALYSIS_SIZE[0]):
        frames = np.stack(
            [cv2.resize(f, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA) for f in frames]
        )
    lum = visual.luma(frames)
    small = lum[:, ::4, ::4]
    z = small - small.mean(axis=(1, 2), keepdims=True)
    z /= np.sqrt((z**2).mean(axis=(1, 2), keepdims=True)) + 1e-6
    struct = np.zeros(len(lum), dtype=np.float32)
    if len(lum) > 1:
        corr = (z[1:] * z[:-1]).mean(axis=(1, 2))
        struct[1:] = np.clip(1 - corr, 0, 2) / 2
    hsv = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2HSV) for f in frames[:, ::4, ::4]])
    hbin = (hsv[..., 0].astype(int) * 8) // 180
    vbin = (hsv[..., 2].astype(int) * 4) // 256
    codes = (hbin * 4 + vbin).reshape(len(frames), -1)
    hist = np.stack([np.bincount(c, minlength=32) for c in codes]).astype(np.float32)
    hist /= hist.sum(axis=1, keepdims=True)
    return VideoFeatures(
        bright=visual.mean_luma(lum),
        change=visual.frame_diff(lum),
        motion=visual.flow_magnitude(lum),
        cuts=detect_cuts(struct, hist),
        hist=hist,
        flashes=visual.flash_frames(visual.transitions(lum)),
    )


def detect_cuts(struct: np.ndarray, hist: np.ndarray) -> np.ndarray:
    """絵の構造の変化 (0〜1) と色のヒストグラムから、ハードカットのフレームを 1 にした配列。"""
    n = len(struct)
    out = np.zeros(n, dtype=np.int8)
    last = -CUT_MERGE - 1
    for i in range(1, n):
        around = np.concatenate(
            [struct[max(0, i - CUT_RADIUS) : i], struct[i + 1 : i + CUT_RADIUS + 1]]
        )
        local = struct[i] - (np.median(around) if len(around) else 0.0)
        before = hist[max(0, i - CUT_WINDOW) : i].mean(axis=0)
        after = hist[i : i + CUT_WINDOW].mean(axis=0)
        if local > CUT_LOCAL_STRUCT and 0.5 * np.abs(before - after).sum() > CUT_HIST:
            if i - last > CUT_MERGE:
                out[i] = 1
            last = i
    return out


# ── 小さな計算 ──────────────────────────────────────────────


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = np.percentile(x, [5, 95]) if len(x) else (0.0, 0.0)
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """順位相関。どちらかが一定なら 0。"""

    def rank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="stable")
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        for v in np.unique(x):  # 同じ値は平均の順位
            idx = x == v
            r[idx] = r[idx].mean()
        return r

    a, b = np.asarray(a, float), np.asarray(b, float)
    return _pearson(rank(a), rank(b))


def peaks(x: np.ndarray, radius: int = 3, k: float = 0.5) -> np.ndarray:
    """山のフレーム番号 (前後 radius フレームで最大、かつ平均 + k × 標準偏差を超える)。"""
    if len(x) == 0:
        return np.array([], dtype=int)
    x = np.asarray(x, dtype=float)
    thr = x.mean() + k * x.std()
    padded = np.pad(x, radius, constant_values=-np.inf)
    local_max = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1).max(axis=1)
    rising = np.concatenate([[True], x[1:] > x[:-1]])
    return np.nonzero((x > thr) & (x == local_max) & rising)[0]


def match_rate(events: np.ndarray, targets: np.ndarray, tol: int = HIT_TOL) -> float:
    """events のうち、targets のどれかと tol フレーム以内にあるものの割合 (events がなければ 0)。"""
    if len(events) == 0:
        return 0.0
    if len(targets) == 0:
        return 0.0
    t = np.sort(targets)
    idx = np.clip(np.searchsorted(t, events), 0, len(t) - 1)
    near = np.minimum(np.abs(events - t[idx]), np.abs(events - t[np.maximum(idx - 1, 0)]))
    return float((near <= tol).mean())


def _within(events: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return events[(events >= lo) & (events < hi)]


def f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def lag_factor(lag_ms: float) -> float:
    """全体の遅れによる sync の倍率。"""
    a = abs(lag_ms)
    if a <= LAG_FREE_MS + 1e-6:
        return 1.0
    return max(0.0, 1 - (a - LAG_FREE_MS) / (LAG_ZERO_MS - LAG_FREE_MS))


def best_lag(pulse: np.ndarray, kick: np.ndarray, mask: np.ndarray) -> int:
    """映像の変化がキックから何フレーム遅れているか (正 = 映像が遅い)。

    mask のフレームで、ずれを ±MAX_LAG_FRAMES の範囲で変えて相関が最大になるずれ。
    相関の最大が LAG_MIN_CORR 未満 (キックに反応していない) なら 0。
    """
    best, best_c = 0, -np.inf
    idx = np.nonzero(mask)[0]
    if len(idx) < 10:
        return 0
    for lag in range(-MAX_LAG_FRAMES, MAX_LAG_FRAMES + 1):
        j = idx + lag
        ok = (j >= 0) & (j < len(pulse))
        c = _pearson(pulse[j[ok]], kick[idx[ok]])
        if c > best_c + 1e-9 or (abs(c - best_c) <= 1e-9 and abs(lag) < abs(best)):
            best, best_c = lag, c
    return best if best_c >= LAG_MIN_CORR else 0


# ── 曲の側 ────────────────────────────────────────────────


@dataclass
class Bars:
    starts: list[int]
    """小節ごとの最初のフレーム。最後に曲の終わり (n_frames) を足してある。"""
    energy: np.ndarray
    """小節ごとの曲の相対エネルギー (0〜1)。"""

    def frames(self, b: int) -> slice:
        return slice(self.starts[b], self.starts[b + 1])

    def __len__(self) -> int:
        return len(self.energy)


def cue_switch_frames(
    sheet: dict, bars: Bars, starts: list[int] | None = None
) -> list[tuple[int, int]]:
    """cue.json で素材が切り替わるフレームと、切替にかかるフレーム数。

    同じ素材が続くとき (レンダラはそのまま再生を続ける) と、曲の頭は数えない。
    starts は cue ごとの始まりのフレーム (render.cue_starts)。省略すると小節の頭。
    """
    beat_frames = 60 / sheet["global"]["bpm"] * FPS
    cues = [cue for sec in sheet["sections"] for cue in sec["cues"]]
    if starts is None:
        starts = [bars.starts[cue["bar"]] for cue in cues]
    out, prev = [], None
    for f, cue in zip(starts, cues, strict=True):
        if prev is not None and cue["clip"] != prev:
            out.append((f, int(round(cue["transition"]["beats"] * beat_frames))))
        prev = cue["clip"]
    return out


def make_bars(curves: dict, sheet: dict) -> Bars:
    g = sheet["global"]
    n = curves["n_frames"]
    starts = [0] + [
        min(n, int(round((curves["bar_offset_sec"] + b * g["bar_sec"]) * FPS)))
        for b in range(1, g["n_bars"])
    ]
    starts.append(n)
    mix = (np.asarray(curves["rms"]) + np.asarray(curves["low"]) + np.asarray(curves["kick"])) / 3
    # 曲の終わりより後ろに始まる小節 (n_bars の切り上げで生じる) は、最後のフレームで代表させる
    heads = [min(starts[b], n - 1) for b in range(g["n_bars"])]
    raw = np.array([mix[h : max(h + 1, starts[b + 1])].mean() for b, h in enumerate(heads)])
    return Bars(starts=starts, energy=_norm(raw))


# ── 採点 ──────────────────────────────────────────────────


def _r3(x: float) -> float:
    return round(float(x), 3)


def evaluate(
    video: VideoFeatures, curves: dict, envelope: dict, structure_errors: list[str] | None = None
) -> dict:
    """映像の特徴・curves.json・cue.json から score.json (ルール部分) の中身を作る。"""
    sheet = envelope["cue_sheet"]
    n = min(video.n, curves["n_frames"])
    bars = make_bars(curves, sheet)
    beats = np.nonzero(np.asarray(curves["beats"][:n]))[0]
    off = np.round(beats + 60 / sheet["global"]["bpm"] * FPS / 2).astype(int)
    grid = np.union1d(beats, off)
    """8 分音符の位置 (拍と裏拍)。映像の変化の山がここに乗っていれば、拍に乗っているとみなす
    (ハイハットに反応した裏拍の変化も、拍に乗った変化として数える。裏拍だけにそろうのは別に指摘する)。"""
    kick = np.asarray(curves["kick"][:n], dtype=float)
    kick_hits = np.array(
        [i for i in peaks(kick, radius=2, k=0.0) if kick[i] >= KICK_HIT], dtype=int
    )
    pulse = video.pulse[:n]
    vpeaks = peaks(pulse)
    intensity = video.intensity[:n]
    # 切替 = cue.json の素材の切替 + 映像から見つけたハードカット (cue の切替と重なるものを除く)
    g = sheet["global"]
    timing = Timing(n, g["bpm"], g["bar_sec"], curves["bar_offset_sec"], hits_of(curves))
    starts = cue_starts([cue for sec in sheet["sections"] for cue in sec["cues"]], timing)
    switches = [(f, length) for f, length in cue_switch_frames(sheet, bars, starts) if f < n]
    seen = [
        f
        for f in np.nonzero(video.cuts[:n])[0]
        if not any(s - CUT_MERGE <= f <= s + length + CUT_MERGE for s, length in switches)
    ]
    cut_frames = np.array(sorted([s for s, _ in switches] + seen), dtype=int)
    issues: list[dict] = []

    # 小節ごと
    timeline, bar_int = [], []
    for b in range(len(bars)):
        sl = bars.frames(b)
        lo, hi = sl.start, min(sl.stop, n)
        if hi <= lo:
            lo, hi = max(0, n - 1), n
        vp, kh = _within(vpeaks, lo, hi), _within(kick_hits, lo, hi)
        cuts = len(_within(cut_frames, lo, hi))
        allow = CUT_BASE + CUT_PER_ENERGY * bars.energy[b]
        secs = max(1e-6, (hi - lo) / FPS)
        bar_int.append(float(intensity[lo:hi].mean()))
        timeline.append(
            {
                "bar": b,
                "start_sec": _r3(lo / FPS),
                "music_energy": _r3(bars.energy[b]),
                "visual_intensity": _r3(bar_int[-1]),
                "hit_precision": _r3(match_rate(vp, grid)),
                "hit_recall": _r3(match_rate(kh, vpeaks)),
                "cuts": cuts,
                "cut_allow": _r3(allow),
                "flash_per_sec": _r3(video.flashes[lo:hi].sum() / secs),
            }
        )
    bar_int = np.array(bar_int)

    # 小節ごとの calm: 前後 4 小節の平均の切替回数が許容を超えた分を減点
    calm_of_bar, busy = [], []
    for b, t in enumerate(timeline):
        win = timeline[max(0, b - CALM_SPAN[0]) : b + CALM_SPAN[1] + 1]
        rate = sum(w["cuts"] for w in win) / len(win)
        allow = t["cut_allow"]
        calm_of_bar.append(1.0 if rate <= allow else max(0.0, 1 - (rate - allow) / allow))
        if rate > allow:
            busy.append(b)

    # arc: 小節ごとの曲のエネルギーと映像の強さ
    arc = max(0.0, spearman(bars.energy, bar_int))

    # 全体の遅れ (盛り上がる小節で、キックと映像の変化の相互相関が最大になるずれ)
    loud = np.zeros(n, dtype=bool)
    for b in range(len(bars)):
        if bars.energy[b] >= LOUD_ENERGY:
            loud[bars.frames(b)] = True
    loud = loud[:n]
    if loud.sum() < FPS:
        loud[:] = True
    lag = best_lag(pulse, kick, loud)
    lag_ms = lag * 1000 / FPS

    # 区間ごと
    sections_out, sync_parts, calm_bars = [], [], []
    for sec in sheet["sections"]:
        b0, b1 = sec["bars"]
        lo, hi = bars.starts[b0], min(bars.starts[b1 + 1], n)
        if hi - lo < 2:
            lo, hi = max(0, hi - 2), max(hi, 2)
        e = float(bars.energy[b0 : b1 + 1].mean())
        p = match_rate(_within(vpeaks, lo, hi), grid)
        r = match_rate(_within(kick_hits, lo, hi), vpeaks)
        react = {
            d: _r3(_pearson(pulse[lo:hi], np.asarray(curves[d][lo:hi], float)))
            for d in ("kick", "snare", "hihat")
        }
        level = (np.clip(video.bright[lo:hi], 0, 1) + intensity[lo:hi]) / 2
        for d in ("low", "high", "rms"):
            react[d] = _r3(_pearson(level, np.asarray(curves[d][lo:hi], float)))
        corr = np.mean([max(0.0, react[d]) for d in ("kick", "snare", "rms")])
        sync = (f1(p, r) + corr) / 2 * lag_factor(lag_ms)
        calm_sec = [calm_of_bar[b] for b in range(b0, b1 + 1)]
        calm_bars += calm_sec
        flash_max = visual.flash_rate_max(video.flashes[lo:hi], FPS)
        sections_out.append(
            {
                "id": sec["id"],
                "label": sec["label"],
                "music_rel_energy": _r3(e),
                "visual_intensity": _r3(bar_int[b0 : b1 + 1].mean()),
                "sync": _r3(sync),
                "calm": _r3(np.mean(calm_sec)),
                "flash_max": _r3(flash_max),
                "reactivity": react,
            }
        )
        if e >= LOUD_ENERGY:
            sync_parts.append((sync, hi - lo))
            if sync < SYNC_TARGET:
                top = max(("kick", "snare", "hihat"), key=lambda d: react[d])
                issues.append(
                    {
                        "section": sec["id"],
                        "metric": "sync",
                        "value": _r3(sync),
                        "target": f">={SYNC_TARGET:.2f}",
                        "note": "盛り上がる区間なのに、映像の変化が拍とそろっていません"
                        f"（拍に乗った変化 {p * 100:.0f}%、キック一致率 {r * 100:.0f}%、"
                        f"最も反応している音は {top}）",
                    }
                )
    if not sync_parts:  # 盛り上がる区間がなければ、全区間で測る
        sync_parts = [(s["sync"], 1) for s in sections_out]
    sync_all = sum(s * w for s, w in sync_parts) / sum(w for _, w in sync_parts)

    # 裏拍: 盛り上がる区間で、映像の変化の山が表拍より裏拍にそろっている
    loud_peaks = vpeaks[loud[vpeaks]]
    on_rate, off_rate = match_rate(loud_peaks, beats), match_rate(loud_peaks, off)
    offbeat = off_rate >= 0.5 and off_rate > 2 * on_rate
    if offbeat:
        issues.append(
            {
                "metric": "sync",
                "value": _r3(off_rate),
                "note": "映像の変化が裏拍にそろっています"
                f"（裏拍 {off_rate * 100:.0f}%・表拍 {on_rate * 100:.0f}%）",
            }
        )
    # 裏拍にそろっているときの遅れ (半拍ぶん) は、裏拍の指摘だけにする
    if abs(lag_ms) > LAG_FREE_MS + 1e-6 and not offbeat:
        word = "遅れて" if lag_ms > 0 else "進んで"
        issues.append(
            {
                "metric": "sync",
                "value": _r3(lag_ms),
                "target": f"|lag_ms|<={LAG_FREE_MS:.0f}",
                "note": f"映像が音より {abs(lag_ms):.0f}ms {word}います",
            }
        )
    if arc < PASS_EACH:
        issues.append(
            {
                "metric": "arc",
                "value": _r3(arc),
                "target": f">={PASS_EACH:.2f}",
                "note": "曲の盛り上がりと映像の強さが合っていません",
            }
        )

    # variety: 隣の区間との見た目の差 + 区間の中で曲の変化に映像が追従しているか
    sig = []
    for sec in sheet["sections"]:
        lo = min(bars.starts[sec["bars"][0]], n - 1)
        hi = max(lo + 1, min(bars.starts[sec["bars"][1] + 1], n))
        sig.append((video.hist[lo:hi].mean(axis=0), float(intensity[lo:hi].mean())))
    diffs = [
        min(1.0, (0.5 * np.abs(a[0] - b[0]).sum() + abs(a[1] - b[1])) / VARIETY_REF)
        for a, b in zip(sig[:-1], sig[1:], strict=True)
    ]
    differ = float(np.mean(diffs)) if diffs else 1.0
    follows = []
    for sec in sheet["sections"]:
        b0, b1 = sec["bars"]
        e = bars.energy[b0 : b1 + 1]
        if len(e) >= 4 and np.ptp(e) >= 0.15:
            follows.append(max(0.0, spearman(e, bar_int[b0 : b1 + 1])))
    follow = float(np.mean(follows)) if follows else 1.0
    variety = 0.6 * differ + 0.4 * follow

    calm = float(np.mean(calm_bars)) if calm_bars else 1.0
    if busy:
        issues.append(
            {
                "metric": "calm",
                "value": _r3(calm),
                "note": "素材の切り替えが多すぎる小節があります"
                f"（{len(busy)} 小節。最初は小節 {busy[0]}）",
            }
        )

    bad = (video.bright[:n] < DARK) | (video.bright[:n] > BRIGHT)
    exposure = 1.0 - float(bad.mean())
    if exposure < 0.9:
        issues.append(
            {
                "metric": "exposure",
                "value": _r3(exposure),
                "note": f"暗すぎるか明るすぎるフレームが {bad.mean() * 100:.0f}% あります",
            }
        )

    flash_max = visual.flash_rate_max(video.flashes[:n], FPS)
    hard_ok = flash_max <= visual.FLASH_LIMIT_PER_SEC
    if not hard_ok:
        issues.append(
            {
                "metric": "flash_rate_max",
                "value": _r3(flash_max),
                "target": f"<={visual.FLASH_LIMIT_PER_SEC:.0f}",
                "note": f"点滅が 1 秒あたり {flash_max:.1f} 回あります（上限 3 回）",
            }
        )
    for err in structure_errors or []:
        hard_ok = False
        issues.append(
            {"metric": "structure", "note": f"キューシートの構成の検査を通りません: {err}"}
        )

    metrics = {"sync": sync_all, "arc": arc, "variety": variety, "calm": calm, "exposure": exposure}
    metrics = {k: _r3(min(1.0, max(0.0, v))) for k, v in metrics.items()}
    total = _r3(sum(WEIGHTS[k] * metrics[k] for k in WEIGHTS))
    passed = hard_ok and total >= PASS_TOTAL and all(metrics[k] >= PASS_EACH for k in WEIGHTS)
    return {
        "schema_version": "score-2",
        "scoring_version": SCORING_VERSION,
        "song_id": envelope["song_id"],
        "run_id": envelope["run_id"],
        "hard_ok": hard_ok,
        "pass": passed,
        "total": total,
        "metrics": {**metrics, "flash_rate_max": _r3(flash_max), "lag_ms": _r3(lag_ms)},
        "issues": issues,
        "sections": sections_out,
        "timeline": timeline,
    }


# ── 読み書き ────────────────────────────────────────────────


def load_frames(frames_path: Path) -> np.ndarray:
    """frames.json の JPEG を、160×120 の RGB にして読む。

    レンダラの点滅のガードと同じ読み方 (visual.decode_jpeg_for_analysis) をする。
    """
    doc = json.loads(frames_path.read_text(encoding="utf-8"))
    out = np.empty((len(doc["frames"]), ANALYSIS_SIZE[1], ANALYSIS_SIZE[0], 3), dtype=np.uint8)
    for k, f in enumerate(doc["frames"]):
        path = frames_path.parent / f["file"]
        if not path.exists():
            raise FileNotFoundError(path)
        out[k] = visual.decode_jpeg_for_analysis(path.read_bytes())
    return out


def structure_errors(envelope: dict) -> list[str]:
    """門番の「構成」。行動マスクで守るはずの制約を、念のため validate_cue.py で確かめる。"""
    from src.policy.validate_cue import validate_cue_document

    return validate_cue_document(envelope)


def score_run(run_dir: Path, curves_path: Path) -> Path:
    """run_dir の frames.json と cue.json を採点し、score.json を書いてそのパスを返す。"""
    envelope = json.loads((run_dir / "cue.json").read_text(encoding="utf-8"))
    curves = json.loads(curves_path.read_text(encoding="utf-8"))
    if envelope["song_id"] != curves["song_id"]:
        raise ValueError(f"cue.json と curves.json の曲が違う: {envelope['song_id']}")
    video = measure_video(load_frames(run_dir / "frames.json"))
    score = evaluate(video, curves, envelope, structure_errors(envelope))
    errors = schema_errors(score, "score.schema.json")
    if errors:
        raise ValueError("score.json がスキーマに合わない:\n" + "\n".join(errors))
    path = run_dir / "score.json"
    path.write_text(json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="映像と曲を突き合わせて採点し、score.json を書く")
    parser.add_argument("run_dir", type=Path, help="cue.json と frames.json のある場所")
    parser.add_argument("--curves", type=Path, required=True)
    args = parser.parse_args(argv)
    print(score_run(args.run_dir, args.curves))


if __name__ == "__main__":
    main()
