"""報酬の合成 (RWD-01)。docs/architecture.md §6.2、docs/data_model.md §4。

報酬 = α × ルール評価 + (1 − α) × LLM 評価。門番 (構成・点滅) を通らなければ 0。
drop を遅く流した案は減点し (src/reward/slow_drop.py)、drop の強い小節ほど速く流した案は加点する
(src/reward/fast_peak.py)。どちらも足したあとで 0〜1 に収める。
ルール評価は score.json の `total`、LLM 評価は `llm_judge.score` を使う (どちらも 0〜1)。

LLM 審査役をやめたので、既定は α = 1 (ルール評価だけ)。LLM 評価はなくてよい。α < 1 は、審査役を
試したときの記録 (docs/judge_check.md) を計算し直すために残す。
"""

from __future__ import annotations

DEFAULT_ALPHA = 1.0
SOURCES = ("real", "proxy")


def _check_unit(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} は 0〜1: {value!r}")


def combine(
    rule: float,
    llm: float | None,
    alpha: float = DEFAULT_ALPHA,
    hard_ok: bool = True,
    penalty: float = 0.0,
    bonus: float = 0.0,
) -> float:
    """報酬の値 (小数 3 桁) を返す。

    門番を通らなかった案は審査役に見せなくてよいので、hard_ok が False なら llm は None でよい。
    """
    _check_unit("alpha", alpha)
    _check_unit("rule", rule)
    _check_unit("penalty", penalty)
    _check_unit("bonus", bonus)
    if llm is not None:
        _check_unit("llm", llm)
    if not hard_ok:
        return 0.0
    if llm is None:
        if alpha < 1:
            raise ValueError(f"alpha = {alpha} では LLM 評価が要る (ルールのみなら alpha = 1)")
        base = rule
    else:
        base = alpha * rule + (1 - alpha) * llm
    return round(min(1.0, max(0.0, base - penalty + bonus)), 3)


def make_reward(
    score: dict,
    alpha: float = DEFAULT_ALPHA,
    source: str = "real",
    penalty: float = 0.0,
    bonus: float = 0.0,
) -> dict:
    """score.json (score-2) から `reward` の中身を作る。score は書き換えない。

    `penalty` と `bonus` は、減点・加点があるときだけ書く。
    """
    if source not in SOURCES:
        raise ValueError(f"source は {SOURCES} のどれか: {source!r}")
    judge = score.get("llm_judge")
    llm = judge["score"] if judge is not None else None
    if alpha == 1:
        llm = None  # ルールのみ。審査役の結果があっても報酬には使わない
    rule = score["total"]
    reward = {
        "rule": rule,
        "llm": llm,
        "alpha": alpha,
        "value": combine(rule, llm, alpha, hard_ok=score["hard_ok"], penalty=penalty, bonus=bonus),
        "source": source,
    }
    if penalty:
        reward["penalty"] = round(penalty, 3)
    if bonus:
        reward["bonus"] = round(bonus, 3)
    return reward


def with_reward(
    score: dict,
    alpha: float = DEFAULT_ALPHA,
    source: str = "real",
    penalty: float = 0.0,
    bonus: float = 0.0,
) -> dict:
    """`reward` を追記した score.json の中身を、新しい dict で返す。"""
    return {**score, "reward": make_reward(score, alpha, source, penalty, bonus)}
