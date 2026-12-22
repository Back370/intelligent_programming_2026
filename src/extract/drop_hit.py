"""① の補助: drop の始まりを、低音が入る瞬間に合わせる (EXT-01)。

区間の始まりは小節の頭にそろえているので、実際の drop とずれる曲がある。区間の始まりの近くで
低音が急に大きくなる瞬間を探し、curves.json の `drop_hits` に書く。レンダラと ④ はこの時刻で
素材を切り替える。小節番号・区間・拍は変えない。

低音の変化がはっきりしない drop は書かない (今までどおり小節の頭で切り替わる)。
値は実曲 11 曲で決め、別の 3 曲を耳で聞いて確かめた。
"""

from __future__ import annotations

import numpy as np

HOP = 110
N_FFT = 1024
BASS_HZ = (30, 150)
SEARCH_BEATS = 6.0
"""区間の始まりの前後、この拍数の中で探す。"""
WINDOW_BEATS = 2.0
"""この拍数ぶんの低音の平均を、前と後ろで比べる。"""
FLOOR_DB = 30.0
"""曲の大きいところ (95 パーセンタイル) より、これ以上小さい値は同じとみなす。"""
MIN_STEP_DB = 6.0
"""前と後ろの差がこれ未満なら、はっきりしないとみなす。"""
NEAR_BEATS = 0.15
MIN_SHIFT_SEC = 0.05
"""小節の頭との差がこれ未満なら、書かない。"""


def find_hit(bass: np.ndarray, dt: float, start_sec: float, beat_sec: float) -> float | None:
    """start_sec の近くで低音が入る時刻 (秒)。はっきりしなければ None。

    bass は dt 秒ごとの低音のパワー。
    """
    db = 10 * np.log10(np.asarray(bass, dtype=float) + 1e-9)
    top = np.percentile(db, 95)
    total = np.concatenate([[0.0], np.cumsum(np.clip(db, top - FLOOR_DB, top))])
    w = int(WINDOW_BEATS * beat_sec / dt)
    center, reach = int(start_sec / dt), int(SEARCH_BEATS * beat_sec / dt)
    lo, hi = max(w, center - reach), min(len(db) - w - 1, center + reach)
    if w < 1 or hi <= lo:
        return None
    i = np.arange(lo, hi)
    step = (total[i + w] - 2 * total[i] + total[i - w]) / w
    best = int(step.argmax())
    if step[best] < MIN_STEP_DB:
        return None
    if lo <= center < hi:  # 今の時刻のすぐ近くが同じくらい良ければ、そちらを選ぶ
        near = int(NEAR_BEATS * beat_sec / dt)
        a = max(0, center - lo - near)
        around = step[a : center - lo + near + 1]
        if around.max() >= 0.9 * step[best]:
            best = a + int(around.argmax())
    return float((lo + best) * dt)


def drop_hits(y: np.ndarray, sr: int, sections: list[dict], beat_sec: float) -> list[dict]:
    """drop ごとの {"bar": 始まりの小節, "sec": 低音が入る時刻}。ずれが小さいものは書かない。"""
    import librosa

    drops = [s for s in sections if s["label"] == "drop" and s["bars"][0] > 0]
    if not drops:
        return []
    power = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    bass = power[(freqs > BASS_HZ[0]) & (freqs < BASS_HZ[1])].sum(axis=0)
    out = []
    for s in drops:
        sec = find_hit(bass, HOP / sr, s["start_sec"], beat_sec)
        if sec is not None and abs(sec - s["start_sec"]) >= MIN_SHIFT_SEC:
            out.append({"bar": s["bars"][0], "sec": round(sec, 3)})
    return out
