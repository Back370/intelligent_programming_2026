"""注文を訳す LLM の呼び出し (ORD-01)。

OpenAI 互換の chat completions API で呼ぶので、手元の Ollama でも、サーバーの vLLM でも同じ形で
使える。文字だけのモデルでよい。標準ライブラリ (urllib) だけで呼ぶ。

つなぎ先は環境変数で変えられる (何も設定しなければ、手元の Ollama):
- ORDER_LLM_URL: 例 `http://localhost:11434/v1`
- ORDER_LLM_MODEL: モデルの名前
- ORDER_LLM_API_KEY: API キー (要るサーバーだけ。.env に置き、commit しない)
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5:7b-instruct"


class OrderLLMError(RuntimeError):
    """注文を訳す LLM を呼べない、または答えが読めない。"""


class OrderLLM:
    """発言の並びと答えの形 (JSON Schema) を渡し、答えの JSON を返す。temperature は 0。

    Args:
        base_url: 省略すると ORDER_LLM_URL、それもなければ手元の Ollama。
        model: 省略すると ORDER_LLM_MODEL、それもなければ DEFAULT_MODEL。
        timeout: 1 回の呼び出しを待つ秒数。最初の 1 回はモデルの読み込みで数十秒かかる。
    """

    def __init__(
        self, base_url: str | None = None, model: str | None = None, timeout: float = 180.0
    ) -> None:
        self.base_url = (base_url or os.environ.get("ORDER_LLM_URL") or DEFAULT_URL).rstrip("/")
        self.model = model or os.environ.get("ORDER_LLM_MODEL") or DEFAULT_MODEL
        self.timeout = timeout

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("ORDER_LLM_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                return json.loads(res.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            raise OrderLLMError(f"注文を訳す LLM がエラーを返した ({e.code}): {detail}") from e
        except OSError as e:  # つながらない・時間切れ
            raise OrderLLMError(
                f"注文を訳す LLM につながらない ({self.base_url}): {e}。"
                "手元で動かすなら `ollama serve` を立てる。注文なしなら LLM は要らない"
            ) from e

    def ask(self, messages: list[dict], schema: dict) -> dict:
        response = self._post(
            {
                "model": self.model,
                "temperature": 0,
                "messages": messages,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "theme", "schema": schema, "strict": True},
                },
            }
        )
        text = response["choices"][0]["message"]["content"]
        try:
            answer = json.loads(text)
        except json.JSONDecodeError as e:
            raise OrderLLMError(f"LLM の答えが JSON ではない: {text[:300]}") from e
        if missing := [key for key in schema.get("required", []) if key not in answer]:
            # response_format を無視するサーバーにつなぐと起きる
            raise OrderLLMError(f"LLM の答えに {' '.join(missing)} がない: {text[:300]}")
        return answer
