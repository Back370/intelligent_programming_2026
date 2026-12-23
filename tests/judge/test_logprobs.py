import math

import pytest

from src.judge.logprobs import expected, value_probs


def response(tokens: list[tuple[str, dict[str, float]]]) -> dict:
    """[(書いたトークン, {候補: 確率})] から、OpenAI 互換の logprobs 付きの応答を作る。"""
    content = []
    for tok, alts in tokens:
        top = [{"token": t, "logprob": math.log(p)} for t, p in alts.items()]
        content.append({"token": tok, "logprob": math.log(alts.get(tok, 1.0)), "top_logprobs": top})
    text = "".join(t for t, _ in tokens)
    return {"choices": [{"message": {"content": text}, "logprobs": {"content": content}}]}


def test_value_probs_reads_the_value_token():
    r = response(
        [
            ('{"', {}),
            ("winner", {}),
            ('":', {}),
            (' "', {}),
            ("A", {"A": 0.6, "B": 0.3, "t": 0.05, "x": 0.05}),
            ('"}', {}),
        ]
    )

    probs = value_probs(r, "winner", ["A", "B", "tie"])

    # 値の書き出しでない候補 (x) は数えずに、足して 1 にする
    assert probs == pytest.approx({"A": 0.6 / 0.95, "B": 0.3 / 0.95, "tie": 0.05 / 0.95})


def test_value_probs_handles_quote_merged_into_value_token():
    r = response([('{"winner": ', {}), ('"B', {'"B': 0.7, '"A': 0.2, "B": 0.1}), ('"}', {})])

    probs = value_probs(r, "winner", ["A", "B", "tie"])

    # 前の文字 (") から始まる候補だけを比べる
    assert probs == pytest.approx({"A": 0.2 / 0.9, "B": 0.7 / 0.9, "tie": 0.0})


def test_value_probs_reads_second_key_and_numbers():
    r = response(
        [
            ('{"motion": ', {}),
            ("4", {"4": 0.5, "5": 0.5}),
            (', "brightness": ', {}),
            ("2", {"2": 0.8, "1": 0.2}),
            ("}", {}),
        ]
    )

    probs = value_probs(r, "brightness", ["1", "2", "3", "4", "5"])

    assert probs["2"] == pytest.approx(0.8) and expected(probs) == pytest.approx(1.8)


def test_value_probs_is_none_without_logprobs_or_key():
    assert value_probs({"choices": [{"message": {"content": "{}"}}]}, "winner", ["A"]) is None
    assert value_probs(response([('{"score": ', {}), ("3", {"3": 1.0})]), "winner", ["A"]) is None
