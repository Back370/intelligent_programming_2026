"""drop を遅く流す選び方への減点 (RWD-01)。docs/architecture.md §6.2。

ルール評価の arc は、曲と映像の強さの順位だけを見る。そのため「drop の中で弱い小節を遅くする」
選び方と「強い小節を速くする」選び方を区別できない。ほしいのは後者なので、drop の小節のうち
遅い速さで流した割合に比例して報酬を減らす。速く流すことへの加点はしない (曲に関係なく、
drop を全部 2 倍で流す選び方を誘うため)。
"""

from __future__ import annotations

from collections.abc import Iterable

SLOW_SPEED = 0.5
"""この速さ以下を「遅い」と数える。"""
SLOW_DROP_WEIGHT = 0.15
"""drop を全部遅く流したときの減点。遅い drop を 1 倍に替えたときに失う total は、遅い割合 1 あたり
0.131 以下が 95% (学習・検証用 21 曲 × 学習した方策 4 本) なので、それを少し上回る値にした。"""


def slow_drop_rate(sheets: Iterable[dict]) -> float | None:
    """drop の小節のうち、遅い速さで流した割合 (0〜1)。drop がなければ None。"""
    bars = slow = 0
    for sheet in sheets:
        for section in sheet["sections"]:
            if section["label"] != "drop":
                continue
            for cue in section["cues"]:
                bars += cue["n_bars"]
                slow += cue["n_bars"] * (cue["speed"] <= SLOW_SPEED)
    return slow / bars if bars else None


def slow_drop_penalty(sheet: dict, weight: float = SLOW_DROP_WEIGHT) -> float:
    """1 案の減点 (0〜weight)。drop がなければ 0。"""
    if not 0 <= weight <= 1:
        raise ValueError(f"減点の重みは 0〜1: {weight!r}")
    return weight * (slow_drop_rate([sheet]) or 0.0)
