"""① パラメータ抽出 (EXT-01): 音声ファイルから brief.json と curves.json を作る。

docs/data_model.md §1・§2。librosa だけで次の順に求める。

1. テンポと拍: 曲の途中でテンポが変わらないと見なし、librosa の推定を出発点に、
   低音の立ち上がりが最もよく乗る等間隔の拍の並び (BPM と位相) を探す
2. 小節の頭: スネアの乗る 2・4 拍目の前の拍を候補にし、残る 2 通りは
   小節ごとの音量の段差が最も大きく出る方を選ぶ (区間の変わり目は小節の頭にあるため)
3. フレームごと (30fps) の値: 帯域ごとの音量、打楽器ごとの立ち上がり、音量、周波数の重心など。
   曲内の 5〜95 パーセンタイルで 0〜1 に正規化する
4. 区間: 小節ごとの特徴の自己類似行列から変わり目を探し (Foote の novelty)、
   区間のエネルギーと前後の並びから intro / build / drop / break / verse / outro を付ける

allin1 (曲の構成の推定) は macOS で入れにくいため使わない。

使い方:
    python -m src.extract.extract_params song.wav [--data-dir data]
    → data/<song_id>/brief.json と curves.json を書く
    --trace <フォルダ> で、途中の値と判断の理由を残す (src/trace.py)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src import trace
from src.extract.check import brief_errors, curves_errors, song_errors
from src.extract.drop_hit import drop_hits

ANALYZER = {"method": "librosa", "version": "extract_params-1.0"}
SR = 22050
FPS = 30
HOP = SR // FPS  # 735 サンプル = 1/30 秒
N_FFT = 1024
"""フレームごとの値の窓。長いと立ち上がりが早めに出る (2048 で約 25ms)。"""
BEAT_N_FFT = 512
BEAT_HOP = 256  # 拍の位置を細かく求めるときの間隔 (約 11.6ms)

BANDS_HZ = {"low": (20, 200), "mid": (200, 2000), "high": (2000, SR / 2)}
DRUM_BANDS_HZ = {"kick": (30, 150), "snare": (150, 4000), "hihat": (7000, SR / 2)}
DRUM_DECAY = 0.6
"""打楽器の強さの減衰 (1 フレームあたり)。立ち上がりの 1 フレームだけでなく、少し尾を引かせる。"""

DROP_ENERGY = 0.7
DROP_MARGIN = 0.15
"""drop は、曲の中で最もエネルギーの高い区間からこの差以内の区間に限る。"""
BREAK_ENERGY = 0.4
INTRO_OUTRO_ENERGY = 0.6
TREND_DELTA = 0.15
"""区間の頭から終わりまでのエネルギーの変化がこれを超えたら rising / falling。"""
MIN_SECTION_BARS = 4
SILENT_RMS = 0.05
"""小節の rms (曲の中で 0〜1 にそろえた値) の平均がこれ未満なら、無音の小節とみなす。"""
OFFSET_SNAP_SEC = 0.05
"""小節の頭が曲の頭よりこれ以内だけ前なら、0 番の小節は曲の頭から始まるとみなす。"""


# ── 共通の小さな計算 (librosa を使わない。CI でもテストする) ──────────────────


def song_id_of(path: Path) -> str:
    """音声ファイルの SHA-1 の先頭 12 文字。"""
    digest = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def normalize(x: np.ndarray) -> np.ndarray:
    """曲内の 5〜95 パーセンタイルで 0〜1 にする (外れた値は 0 か 1 に切る)。"""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    lo, hi = np.percentile(x, [5, 95])
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def round3(x: np.ndarray) -> list[float]:
    return [round(float(v), 3) for v in x]


def decay_envelope(x: np.ndarray, decay: float = DRUM_DECAY) -> np.ndarray:
    """立ち上がりの値を持ち、1 フレームごとに decay 倍で減らす (ピークホールド)。"""
    out = np.empty_like(x, dtype=float)
    prev = 0.0
    for i, v in enumerate(x):
        prev = max(float(v), prev * decay)
        out[i] = prev
    return out


def bar_offset(first_downbeat_sec: float, bar_sec: float) -> float:
    """0 番の小節の頭の時刻 (0 ≤ 値 < bar_sec)。

    最初に見つかった小節の頭から bar_sec ずつさかのぼり、曲の頭を過ぎない最後の位置。
    それより前 (弱起や無音) は 0 番の小節に含める。
    """
    offset = first_downbeat_sec % bar_sec
    if offset > bar_sec - OFFSET_SNAP_SEC:  # 曲の頭の少し前に小節の頭があるときは 0 とみなす
        offset = 0.0
    return round(offset, 3)


def trend_of(bar_energy: np.ndarray) -> str:
    """区間の中でエネルギーが上がるか・下がるか。直線で近似した頭と終わりの差で決める。"""
    if len(bar_energy) < 2:
        return "flat"
    slope = np.polyfit(np.arange(len(bar_energy)), bar_energy, 1)[0]
    delta = slope * (len(bar_energy) - 1)
    if delta > TREND_DELTA:
        return "rising"
    if delta < -TREND_DELTA:
        return "falling"
    return "flat"


def label_sections(energies: list[float], trends: list[str]) -> list[str]:
    """区間のエネルギーと並びから、区間の種類を付ける。上から順に当てはめる。

    - 最初の区間で INTRO_OUTRO_ENERGY 未満なら intro、最後の区間なら outro
    - 上がっていき、次の区間のほうがエネルギーが高ければ build
      (build は drop の直前で drop 並みに大きくなることがあるので、drop より先に見る)
    - エネルギーが DROP_ENERGY 以上で、曲の最大から DROP_MARGIN 以内なら drop
    - drop の直前で BREAK_ENERGY 以上なら build
    - BREAK_ENERGY 未満なら break、それ以外は verse
    """
    n = len(energies)
    top = max(energies)

    def is_drop(e: float) -> bool:
        return e >= DROP_ENERGY and e >= top - DROP_MARGIN

    labels, reasons = [], []
    for i, (e, t) in enumerate(zip(energies, trends, strict=True)):
        nxt = energies[i + 1] if i + 1 < n else None
        if i == 0 and e < INTRO_OUTRO_ENERGY:
            label, why = "intro", f"最初の区間で energy < {INTRO_OUTRO_ENERGY}"
        elif i == n - 1 and n > 1 and e < INTRO_OUTRO_ENERGY:
            label, why = "outro", f"最後の区間で energy < {INTRO_OUTRO_ENERGY}"
        elif t == "rising" and nxt is not None and nxt > e:
            label, why = "build", "上がっていき、次の区間のほうが energy が高い"
        elif is_drop(e):
            label, why = (
                "drop",
                f"energy ≥ {DROP_ENERGY} で、曲の最大 {top:.3f} から {DROP_MARGIN} 以内",
            )
        elif nxt is not None and is_drop(nxt) and e >= BREAK_ENERGY:
            label, why = "build", f"次の区間が drop で、energy ≥ {BREAK_ENERGY}"
        elif e < BREAK_ENERGY:
            label, why = "break", f"energy < {BREAK_ENERGY}"
        else:
            label, why = "verse", "どの規則にも当てはまらない"
        labels.append(label)
        reasons.append(why)
    trace.note(label_reasons=reasons)
    return labels


def pick_boundaries(novelty: np.ndarray, phrase_phase: int, min_len: int) -> list[int]:
    """区間の変わり目の小節番号を選ぶ (0 番は含めない)。

    novelty[b] は小節 b の頭での変わり具合。4 小節のまとまりの頭 (b % 4 == phrase_phase) を
    優先し、平均 + 0.5 × 標準偏差を超える山を、強い順に min_len 小節以上離して選ぶ。
    """
    n = len(novelty)
    if n < 2 * min_len:
        return []
    weight = np.array([1.0 if b % 4 == phrase_phase else 0.5 for b in range(n)])
    score = novelty * weight
    threshold = score[1:].mean() + 0.5 * score[1:].std()
    picked: list[int] = []
    decisions = []
    for b in np.argsort(-score):
        b = int(b)
        if score[b] <= threshold:
            continue
        if b < min_len or n - b < min_len:
            decisions.append({"bar": b, "score": score[b], "result": "曲の端に近すぎる"})
            continue
        if all(abs(b - p) >= min_len for p in picked):
            picked.append(b)
            decisions.append({"bar": b, "score": score[b], "result": "選んだ"})
        else:
            decisions.append({"bar": b, "score": score[b], "result": "選んだ変わり目に近すぎる"})
    trace.record(
        "boundaries",
        phrase_phase=phrase_phase,
        min_len=min_len,
        threshold=threshold,
        over_threshold=decisions,
        picked=sorted(picked),
    )
    return sorted(picked)


def split_silent_tail(
    spans: list[tuple[int, int]], labels: list[str], bar_rms: np.ndarray
) -> tuple[list[tuple[int, int]], list[str]]:
    """最後の区間が outro でなく、曲の終わりに無音の小節があれば、そこを outro の区間に分ける。

    曲の終わりの数小節は無音のことが多い。最後の区間が drop のまま終わると、無音の小節にも
    drop の映像が流れる (docs/retrain_check.md §7)。無音の小節が最後の区間の全部なら分けない。
    """
    a, b = spans[-1]
    k = 0
    while k < b - a and bar_rms[b - 1 - k] < SILENT_RMS:
        k += 1
    if labels[-1] == "outro" or k == 0 or k == b - a:
        return spans, labels
    return [*spans[:-1], (a, b - k), (b - k, b)], [*labels, "outro"]


# ── 音の解析 (librosa を使う) ──────────────────────────────────────


@dataclass
class BeatGrid:
    bpm: float
    first_beat_sec: float
    downbeat_index: int
    """最初の拍から数えて何番目の拍が小節の頭か (0〜3)。"""

    @property
    def beat_sec(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_sec(self) -> float:
        return 4 * self.beat_sec

    @property
    def first_downbeat_sec(self) -> float:
        return self.first_beat_sec + self.downbeat_index * self.beat_sec

    def beat_times(self, duration: float) -> np.ndarray:
        return np.arange(self.first_beat_sec, duration, self.beat_sec)


def _band_rows(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (freqs >= lo) & (freqs < hi)


def _sample_at(env: np.ndarray, env_fps: float, times: np.ndarray) -> np.ndarray:
    idx = np.clip(np.round(times * env_fps).astype(int), 0, len(env) - 1)
    return env[idx]


def estimate_grid(y: np.ndarray, sr: int = SR) -> BeatGrid:
    """等間隔の拍の並び (BPM・最初の拍・小節の頭) を求める。"""
    import librosa

    S = np.abs(librosa.stft(y, n_fft=BEAT_N_FFT, hop_length=BEAT_HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=BEAT_N_FFT)
    logS = np.log1p(S * 1e3)
    flux = np.maximum(0.0, np.diff(logS, axis=1, prepend=logS[:, :1]))
    env_fps = sr / BEAT_HOP
    low_env = flux[_band_rows(freqs, 30, 150)].sum(axis=0)
    snare_env = flux[_band_rows(freqs, 150, 4000)].sum(axis=0)
    all_env = librosa.onset.onset_strength(S=librosa.power_to_db(S), sr=sr, hop_length=BEAT_HOP)

    tempo = float(
        np.atleast_1d(librosa.feature.tempo(onset_envelope=all_env, sr=sr, hop_length=BEAT_HOP))[0]
    )
    librosa_tempo = tempo
    while tempo < 90:
        tempo *= 2
    while tempo > 180:
        tempo /= 2
    trace.record("tempo", librosa_bpm=librosa_tempo, folded_bpm=tempo, range=[90, 180])

    duration = len(y) / sr
    best = (-1.0, tempo, 0.0)
    drive = low_env + 0.5 * all_env
    for bpm in np.arange(tempo * 0.97, tempo * 1.03, 0.02):
        beat = 60.0 / bpm
        phases = np.arange(0.0, beat, 1.0 / env_fps)
        times = phases[:, None] + np.arange(0.0, duration - beat, beat)[None, :]
        score = _sample_at(drive, env_fps, times).mean(axis=1)
        k = int(np.argmax(score))
        if score[k] > best[0]:
            best = (float(score[k]), float(bpm), float(phases[k]))
    best_score, bpm, phase = best
    trace.record(
        "grid",
        search_bpm=[tempo * 0.97, tempo * 1.03, 0.02],
        bpm=bpm,
        first_beat_sec=phase,
        score=best_score,
        note="低音の立ち上がり + 0.5 × 全体の立ち上がりが、等間隔の拍に最もよく乗る BPM と位相",
    )

    beat = 60.0 / bpm
    beats = np.arange(phase, duration, beat)
    snare_at = _sample_at(snare_env, env_fps, beats + 0.01)
    per_phase = np.array([snare_at[p::4].mean() if len(snare_at[p::4]) else 0.0 for p in range(4)])
    # 小節の頭 p なら、スネアは p+1 と p+3 拍目に乗る
    snare_score = np.array(
        [
            per_phase[(p + 1) % 4] + per_phase[(p + 3) % 4] - per_phase[p] - per_phase[(p + 2) % 4]
            for p in range(4)
        ]
    )
    rms_env = np.log1p(S.sum(axis=0))
    step_score = np.zeros(4)
    for p in range(4):
        starts = beats[p::4]
        if len(starts) < 3:
            continue
        bar_rms = np.array(
            [
                rms_env[
                    int(a * env_fps) : max(int(a * env_fps) + 1, int((a + 4 * beat) * env_fps))
                ].mean()
                for a in starts
                if a + 4 * beat <= duration
            ]
        )
        step_score[p] = float(np.sum(np.diff(bar_rms) ** 2))
    snare_clear = bool(np.ptp(snare_score) > 0.1 * (np.abs(per_phase).mean() + 1e-9))
    if snare_clear:
        first = int(np.argmax(snare_score))
        candidates = [first, (first + 2) % 4]
    else:
        candidates = [0, 1, 2, 3]
    downbeat = max(candidates, key=lambda p: step_score[p])
    trace.record(
        "downbeat",
        snare_per_phase=per_phase,
        snare_score=snare_score,
        snare_clear=snare_clear,
        candidates=candidates,
        step_score=step_score,
        downbeat_index=downbeat,
        note="スネアが 2・4 拍目に乗る位相で 2 通りに絞り (snare_clear のとき)、"
        "小節ごとの音量の段差 (step_score) が大きい方を小節の頭にする",
    )
    return BeatGrid(bpm=round(bpm, 2), first_beat_sec=phase, downbeat_index=downbeat)


def frame_curves(y: np.ndarray, grid: BeatGrid, sr: int = SR) -> dict[str, np.ndarray]:
    """30fps のフレームごとの値 (正規化前の生の値も含む)。"""
    import librosa

    duration = len(y) / sr
    n = math.ceil(round(duration * FPS, 6))
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    def fit(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)), mode="edge")

    out: dict[str, np.ndarray] = {}
    for name, (lo, hi) in BANDS_HZ.items():
        out[name] = fit(10 * np.log10(S[_band_rows(freqs, lo, hi)].sum(axis=0) + 1e-10))
    out["rms"] = fit(10 * np.log10(S.sum(axis=0) + 1e-10))
    out["centroid"] = fit(librosa.feature.spectral_centroid(S=np.sqrt(S), sr=sr)[0])
    out["onset"] = fit(
        librosa.onset.onset_strength(S=librosa.power_to_db(S), sr=sr, hop_length=HOP)
    )
    logS = np.log1p(S * 1e3)
    flux = np.maximum(0.0, np.diff(logS, axis=1, prepend=logS[:, :1]))
    for name, (lo, hi) in DRUM_BANDS_HZ.items():
        out[name] = fit(decay_envelope(flux[_band_rows(freqs, lo, hi)].sum(axis=0)))

    t = np.arange(n) / FPS
    beats = np.zeros(n, dtype=int)
    downbeats = np.zeros(n, dtype=int)
    for k, bt in enumerate(grid.beat_times(duration)):
        i = int(round(bt * FPS))
        if 0 <= i < n:
            beats[i] = 1
            if (k - grid.downbeat_index) % 4 == 0:
                downbeats[i] = 1
    out["beats"], out["downbeats"] = beats, downbeats
    phase = ((t - grid.first_beat_sec) / grid.beat_sec) % 1.0
    out["beat_phase"] = np.floor(phase * 1000) / 1000  # 1.0 にならないように切り捨てる
    return out


def bar_features(raw: dict[str, np.ndarray], offset: float, bar_sec: float, n_bars: int) -> dict:
    """小節ごとの特徴の平均。区間の変わり目探しと、区間の値に使う。"""
    n = len(raw["rms"])
    keys = ("rms", "low", "mid", "high", "centroid", "onset", "kick", "snare", "hihat")
    norm = {k: normalize(raw[k]) for k in keys}
    feats = {k: np.zeros(n_bars) for k in keys}
    for b in range(n_bars):
        i0 = max(0, int(math.floor((offset + b * bar_sec) * FPS)))
        i1 = min(n, max(i0 + 1, int(math.floor((offset + (b + 1) * bar_sec) * FPS))))
        for k in keys:
            feats[k][b] = norm[k][i0:i1].mean()
    return feats


def novelty_curve(feats: dict, radius: int = 4) -> np.ndarray:
    """小節の頭ごとの変わり具合 (自己類似行列に市松模様のカーネルをかける。Foote 2000)。"""
    X = np.stack([feats[k] for k in feats], axis=1)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    sim = -D
    n = len(X)
    nov = np.zeros(n)
    for b in range(1, n):
        r = min(radius, b, n - b)
        past, fut = slice(b - r, b), slice(b, b + r)
        nov[b] = sim[past, past].mean() + sim[fut, fut].mean() - 2 * sim[past, fut].mean()
    return np.maximum(nov, 0.0)


def make_sections(
    feats: dict, offset: float, bar_sec: float, n_bars: int, duration: float
) -> list[dict]:
    """区間の一覧 (brief.json の sections)。"""
    energy_bar = normalize((feats["rms"] + feats["low"] + feats["kick"]) / 3)
    nov = novelty_curve(feats)
    phrase_phase = int(np.argmax([nov[r::4].sum() for r in range(4)]))
    min_len = MIN_SECTION_BARS if n_bars >= 2 * MIN_SECTION_BARS else 1
    bounds = [0, *pick_boundaries(nov, phrase_phase, min_len), n_bars]

    density = normalize(feats["onset"])
    if trace.active():
        for b in range(n_bars):
            trace.record(
                "bar",
                bar=b,
                start_sec=offset + b * bar_sec if b > 0 else 0.0,
                energy=energy_bar[b],
                novelty=nov[b],
                density=density[b],
                **{k: feats[k][b] for k in feats},
            )
    spans = list(zip(bounds[:-1], bounds[1:], strict=True))
    energies = [float(energy_bar[a:b].mean()) for a, b in spans]
    trends = [trend_of(energy_bar[a:b]) for a, b in spans]
    labels = label_sections(energies, trends)
    spans, labels = split_silent_tail(spans, labels, feats["rms"])
    notes = trace.take_notes()
    reasons = notes.get("label_reasons", [None] * len(labels))
    if len(spans) > len(energies):
        energies = [float(energy_bar[a:b].mean()) for a, b in spans]
        trends = [trend_of(energy_bar[a:b]) for a, b in spans]
        tail = spans[-1][1] - spans[-1][0]
        reasons = [*reasons, f"曲の終わりの無音の小節 ({tail} 小節、rms < {SILENT_RMS})"]
    sections = []
    for i, ((a, b), label) in enumerate(zip(spans, labels, strict=True)):
        sections.append(
            {
                "id": f"s{i}",
                "label": label,
                "bars": [a, b - 1],
                "start_sec": round(offset + a * bar_sec, 3) if a > 0 else 0.0,
                "end_sec": round(min(duration, offset + b * bar_sec), 3),
                "energy": round(energies[i], 3),
                "trend": trends[i],
                "low": round(float(feats["low"][a:b].mean()), 3),
                "high": round(float(feats["high"][a:b].mean()), 3),
                "brightness": round(float(feats["centroid"][a:b].mean()), 3),
                "density": round(float(density[a:b].mean()), 3),
            }
        )
        trace.record("section", **sections[-1], label_reason=reasons[i])
    return sections


def analyze(y: np.ndarray, song_id: str, sr: int = SR) -> tuple[dict, dict]:
    """波形から (brief.json, curves.json) の中身を作る。"""
    if sr != SR:
        raise ValueError(f"サンプリング周波数は {SR} にしてから渡す: {sr}")
    duration = round(len(y) / sr, 3)
    grid = estimate_grid(y, sr)
    bar_sec = round(grid.bar_sec, 3)
    offset = bar_offset(grid.first_downbeat_sec, grid.bar_sec)
    n_bars = math.ceil(round((duration - offset) / grid.bar_sec, 6))
    trace.record(
        "bars_layout",
        bpm=grid.bpm,
        bar_sec=grid.bar_sec,
        first_downbeat_sec=grid.first_downbeat_sec,
        bar_offset_sec=offset,
        n_bars=n_bars,
        duration_sec=duration,
    )

    raw = frame_curves(y, grid, sr)
    if trace.active():
        ranges = {}
        for key in ("kick", "snare", "hihat", "low", "mid", "high", "rms", "centroid", "onset"):
            lo, hi = np.percentile(raw[key], [5, 95])
            ranges[key] = {"p5": lo, "p95": hi, "min": raw[key].min(), "max": raw[key].max()}
        trace.record(
            "normalize",
            ranges=ranges,
            note="curves.json の値は (生の値 − p5) / (p95 − p5) を 0〜1 に切ったもの。"
            "low/mid/high/rms は dB、centroid は Hz",
        )
    feats = bar_features(raw, offset, grid.bar_sec, n_bars)
    brief = {
        "schema_version": "brief-1",
        "song_id": song_id,
        "analyzer": dict(ANALYZER),
        "duration_sec": duration,
        "bpm": grid.bpm,
        "time_signature": "4/4",
        "n_bars": n_bars,
        "bar_sec": bar_sec,
        "sections": make_sections(feats, offset, grid.bar_sec, n_bars, duration),
    }
    n = len(raw["rms"])
    curves: dict = {
        "schema_version": "curves-2",
        "song_id": song_id,
        "fps": FPS,
        "duration_sec": duration,
        "n_frames": n,
        "bar_offset_sec": offset,
        "beats": [int(v) for v in raw["beats"]],
        "downbeats": [int(v) for v in raw["downbeats"]],
        "drop_hits": drop_hits(y, sr, brief["sections"], grid.beat_sec),
    }
    trace.record("drop_hits", hits=curves["drop_hits"])
    for key in ("kick", "snare", "hihat", "low", "mid", "high", "rms", "centroid", "onset"):
        curves[key] = round3(normalize(raw[key]))
    curves["beat_phase"] = [float(v) for v in raw["beat_phase"]]
    return brief, curves


def dump_curves(curves: dict) -> str:
    """curves.json の文字列。配列は 1 キー 1 行にして、行数が増えすぎないようにする。"""
    lines = [
        f"  {json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}" for k, v in curves.items()
    ]
    return "{\n" + ",\n".join(lines) + "\n}\n"


def extract(audio_path: Path, song_dir: Path | None = None, data_dir: Path = Path("data")):
    """音声ファイルを解析し、song_dir に brief.json と curves.json を書いて 2 つのパスを返す。

    song_dir を省略すると data_dir/<song_id>/ に書く。検査を通らなければ書かずに止める。
    """
    import librosa

    song_id = song_id_of(audio_path)
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    trace.record(
        "load",
        audio=audio_path,
        song_id=song_id,
        sr=SR,
        n_samples=len(y),
        duration_sec=len(y) / SR,
        peak=float(np.abs(y).max()) if len(y) else 0.0,
        analyzer=ANALYZER,
    )
    brief, curves = analyze(y, song_id)
    errors = brief_errors(brief) + curves_errors(curves) + song_errors(brief, curves)
    trace.record("check", errors=errors)
    if errors:
        raise ValueError(f"{audio_path} の解析結果が検査を通らない:\n" + "\n".join(errors))

    song_dir = song_dir or data_dir / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    brief_path, curves_path = song_dir / "brief.json", song_dir / "curves.json"
    brief_path.write_text(json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    curves_path.write_text(dump_curves(curves), encoding="utf-8")
    trace.record("written", brief=brief_path, curves=curves_path)
    trace.output("brief", brief_path)
    trace.output("curves", curves_path)
    return brief_path, curves_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="音声ファイルから brief.json と curves.json を作る"
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--trace", type=Path, default=None, help="実行の記録 (src/trace.py) を残すフォルダ"
    )
    args = parser.parse_args(argv)
    with trace.recording(args.trace, meta=vars(args)), trace.stage("extract"):
        paths = extract(args.audio, data_dir=args.data_dir)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
