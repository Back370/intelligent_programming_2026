"""drop の中で、強い小節ほど速く流した案への加点 (RWD-01)。docs/architecture.md §6.2。

遅い drop への減点 (slow_drop.py) は遅くすることを止めるだけで、どの小節を速くするかは教えない。
そこで、drop の小節を「速い (1 倍より上)」と「そうでない」に分け、速い小節のほうが曲のエネルギーが
高いほど加点する。

- 全部を同じ速さで流すと 0。drop を全部 2 倍にしても得をしない
- 1 倍以下はどれも同じとみなす。弱い小節を遅くして差をつけても加点しない
- エネルギーがほぼ平らな drop は 0。小さな揺れに合わせて速さを変えさせない
"""

from __future__ import annotations

import numpy as np

FAST_PEAK_WEIGHT = 0.1
"""強い小節を理想どおりに速く流したときの加点。理想の並べ方に替えたときに失う total は、
度合い 1 あたり 0.035 以下が 95% (学習・検証用 21 曲 × 学習した方策 3 本) なので十分に上回り、
遅い drop の減点 (0.15) よりは小さい値にした。"""
MIN_ENERGY_GAP = 0.05
"""drop の小節を強い組と弱い組に最もよく分けても、平均の差がこれより小さければ、平らとみなす。"""


def drop_bars(sheet: dict, energy: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """drop の小節ごとの (曲のエネルギー, 速さ)。energy にない小節は飛ばす。"""
    es, speeds = [], []
    for section in sheet["sections"]:
        if section["label"] != "drop":
            continue
        bar = section["bars"][0]
        for cue in section["cues"]:
            for b in range(bar, bar + cue["n_bars"]):
                if b in energy:
                    es.append(energy[b])
                    speeds.append(cue["speed"])
            bar += cue["n_bars"]
    return np.asarray(es, float), np.asarray(speeds, float)


def fast_peak_score(sheet: dict, timeline: list[dict]) -> float:
    """強い小節を速く流せている度合い (0〜1)。timeline は採点結果の `timeline`。

    速い小節とそうでない小節のエネルギーの平均の差に、両方の小節数を掛けた量を、同じ曲で
    取りうる最大 (強い順に並べて最もよい所で分けたとき) で割る。逆向きなら 0。
    """
    e, speed = drop_bars(sheet, {t["bar"]: t["music_energy"] for t in timeline})
    n, fast = len(e), speed > 1
    if n < 2 or fast.all() or not fast.any():
        return 0.0
    top = np.sort(e)[::-1]
    k = np.arange(1, n)
    head = np.cumsum(top)[:-1]
    gaps = head / k - (top.sum() - head) / (n - k)
    split = gaps * k * (n - k)
    best = int(np.argmax(split))
    if gaps[best] < MIN_ENERGY_GAP:
        return 0.0
    n_fast = int(fast.sum())
    got = (e[fast].mean() - e[~fast].mean()) * n_fast * (n - n_fast)
    return float(np.clip(got / split[best], 0, 1))


def fast_peak_bonus(sheet: dict, timeline: list[dict], weight: float = FAST_PEAK_WEIGHT) -> float:
    """1 案の加点 (0〜weight)。"""
    if not 0 <= weight <= 1:
        raise ValueError(f"加点の重みは 0〜1: {weight!r}")
    return weight * fast_peak_score(sheet, timeline) if weight else 0.0
