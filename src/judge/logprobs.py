"""審査役の答えの確率 (logprobs) を読む (JDG-01)。

「A / B / tie」のような答えの文字だけを使うと、先に見せた案を選ぶ偏りが勝ったときに
判定が割れ、案の差の情報が消える。答えの値を書く位置のトークンの確率を読めば、
偏りに負けた側の確からしさも数字で残る (perception.py・probe_prob.py で使う)。

OpenAI 互換の API (vLLM) に logprobs と top_logprobs を付けて聞くと、
choices[0].logprobs.content に、書いたトークンごとの {token, logprob, top_logprobs} が返る。
"""

from __future__ import annotations

import json
import math
import re

from src.judge.client import ModelMismatchError, OpenAICompatClient
from src.judge.probe import UsageMixin

TOP_LOGPROBS = 10
"""1 トークンごとに返させる候補の数。"""

_STRIP = " \t\n\"'},"


def value_probs(response: dict, key: str, values: list[str]) -> dict[str, float] | None:
    """答えの JSON の key の値が、values のどれになるかの確率 (足して 1 にしたもの)。

    値を書き始めた位置のトークンの候補 (top_logprobs) から、values のどれかの書き出しになって
    いるものを集める。そのトークンが値の前の文字 (`"` など) も含むときは、候補も同じ文字で
    始まるものだけを数える。位置が見つからない・候補に values が 1 つもないときは None。
    """
    choice = response["choices"][0]
    tokens = (choice.get("logprobs") or {}).get("content") or []
    text, starts = "", []
    for tok in tokens:
        starts.append(len(text))
        text += tok["token"]
    m = re.search(rf'"{re.escape(key)}"\s*:\s*"?', text)
    if m is None:
        return None
    pos = m.end()
    for start, tok in zip(starts, tokens, strict=True):
        if start + len(tok["token"]) > pos:
            break
    else:
        return None
    prefix = text[start:pos]
    probs = dict.fromkeys(values, 0.0)
    for alt in tok.get("top_logprobs") or [tok]:
        if not alt["token"].startswith(prefix):
            continue
        rest = alt["token"][len(prefix) :].strip(_STRIP)
        hits = [v for v in values if rest and v.startswith(rest)]
        if len(hits) == 1:
            probs[hits[0]] += math.exp(alt["logprob"])
    total = sum(probs.values())
    if total <= 0:
        return None
    return {v: p / total for v, p in probs.items()}


def expected(probs: dict[str, float]) -> float:
    """数字の値 ("1"〜"5" など) の確率から、期待値を出す。"""
    return sum(float(v) * p for v, p in probs.items())


class JsonProbClient(UsageMixin, OpenAICompatClient):
    """決めたプロンプトと JSON の形で聞き、答えと応答全体 (logprobs 付き) を返す審査役。"""

    def __init__(
        self,
        base_url: str,
        model: str,
        system_prompt: str,
        schema: dict,
        max_tokens: int = 64,
        **kwargs,
    ) -> None:
        super().__init__(base_url, model, **kwargs)
        self.system_prompt = system_prompt
        self.schema = schema
        self.max_tokens = max_tokens

    def request_body(self, content: list[dict]) -> dict:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": self.schema, "strict": True},
            },
        }

    def ask_json(self, content: list[dict]) -> tuple[dict, dict]:
        """(答えの JSON, 応答全体)。"""
        response = self._post(self.request_body(content))
        answered = str(response.get("model", "")).removeprefix("models/")
        if answered != self.model:
            raise ModelMismatchError(f"指定したモデル {self.model} ではなく {answered} が答えた")
        return json.loads(response["choices"][0]["message"]["content"]), response
