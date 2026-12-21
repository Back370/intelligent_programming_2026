"""④' LLM 審査役のモデルの呼び出し (JDG-01)。docs/architecture.md §5.1・§5.2。

OpenAI 互換の chat completions API で呼ぶ。ローカルの vLLM (Qwen3-Omni など) も、
API のモデルも同じ形で呼べるので、候補のモデルを JDG-02 で比べやすい。
標準ライブラリ (urllib) だけで呼ぶ。

- temperature は既定で 0 (ローカルのモデル)。Gemini 3 系は 1.0 を渡す (§5.1)
- 構造化出力 (response_format の json_schema) が使えるモデルでは答えの形を強制する
- 応答のモデルの版が指定と違えば止める (API のモデルは、廃止されると黙って別のモデルに回されるため)
- サーバーが起動中なら、起動しきるまで待って聞き直す。Modal のサーバーは問い合わせが
  ないと止まり、止まった状態からの最初の問い合わせには待たずに 503 を返すか、
  接続を切るため (docs/judge_server.md §6)

API キーは環境変数 JUDGE_API_KEY から読む (.env に置き、commit しない)。
"""

from __future__ import annotations

import base64
import json
import math
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from src.judge.prompt import SYSTEM_PROMPT, VERDICT_SCHEMA

STARTUP_WAIT_SEC = 20 * 60
"""サーバーの起動を待つ時間の上限。Modal の startup_timeout と同じ。"""
STARTUP_RETRY_SEC = 10.0
AUDIO_FORMATS = {".wav": "wav", ".mp3": "mp3", ".flac": "flac", ".m4a": "m4a", ".ogg": "ogg"}


class ModelMismatchError(RuntimeError):
    """応答したモデルが、指定したモデルと違う。"""


class JudgeClient(Protocol):
    """審査役のモデル。ユーザーの発言 (文字・画像・音声の並び) を渡し、答えの文字列を返す。"""

    model: str

    def ask(self, content: list[dict]) -> str: ...


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def image_part(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def audio_part(path: Path) -> dict:
    fmt = AUDIO_FORMATS.get(path.suffix.lower())
    if fmt is None:
        raise ValueError(f"渡せない音声の形式: {path.suffix} ({' / '.join(AUDIO_FORMATS)})")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "input_audio", "input_audio": {"data": data, "format": fmt}}


def sample_frames(frames_path: Path, every_sec: float = 1.0) -> list[Path]:
    """frames.json (frame-1) から、every_sec 秒ごとに 1 コマの JPEG のパスを選ぶ。"""
    doc = json.loads(frames_path.read_text(encoding="utf-8"))
    frames = doc["frames"]
    duration = len(frames) / doc["fps"]
    picks = []
    for k in range(math.ceil(duration / every_sec)):
        i = min(round(k * every_sec * doc["fps"]), len(frames) - 1)
        picks.append(frames_path.parent / frames[i]["file"])
    return picks


def is_starting(error: Exception) -> bool:
    """サーバーが起動中のときに出るエラーか。

    Modal のサーバーは、止まった状態からの問い合わせに 503 を返す。本文が大きいと、
    受け取りきる前に接続を閉じるので、接続切れ (Broken pipe など) になることもある。
    起動の途中で名前解決に失敗したこともある。
    """
    if isinstance(error, urllib.error.HTTPError):
        return error.code == 503
    if isinstance(error, urllib.error.URLError):
        error = error.reason
    return isinstance(error, (ConnectionError, socket.gaierror))


class OpenAICompatClient:
    """OpenAI 互換の API (vLLM の `vllm serve`、Gemini の OpenAI 互換の口など) で呼ぶ審査役。

    Args:
        base_url: 例 `http://localhost:8000/v1`。
        model: モデル ID。応答のモデルがこれと違えば ModelMismatchError で止める。
        temperature: ローカルのモデルは 0。
        structured: 構造化出力で答えの形を強制するか。使えないモデルでは False にする。
        startup_wait: サーバーが起動中のとき、起動しきるまで待つ秒数の上限。
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.0,
        structured: bool = True,
        timeout: float = 600.0,
        api_key: str | None = None,
        startup_wait: float = STARTUP_WAIT_SEC,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.structured = structured
        self.timeout = timeout
        self.api_key = api_key if api_key is not None else os.environ.get("JUDGE_API_KEY")
        self.startup_wait = startup_wait

    def request_body(self, content: list[dict]) -> dict:
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        }
        if self.structured:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "schema": VERDICT_SCHEMA, "strict": True},
            }
        return body

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        deadline = time.monotonic() + self.startup_wait
        while True:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as res:
                    return json.loads(res.read().decode("utf-8"))
            except (urllib.error.URLError, ConnectionError) as e:
                if not is_starting(e) or time.monotonic() >= deadline:
                    raise
                if isinstance(e, urllib.error.HTTPError):
                    e.close()
            self.wait_until_ready(deadline)

    def wait_until_ready(self, deadline: float) -> None:
        """サーバーが起動しきるまで、軽い問い合わせ (GET /models) で待つ。

        起動中のサーバーに重い本文 (base64 の画像と音声で数十 MB) を送り直し続けないため。
        起動中以外の答え (200 も 404 も) が返れば戻る。deadline を過ぎても戻る。
        """
        print(f"審査役のサーバーの起動を待つ (最大 {self.startup_wait:.0f} 秒)", file=sys.stderr)
        req = urllib.request.Request(f"{self.base_url}/models", headers=self._headers())
        while time.monotonic() < deadline:
            time.sleep(STARTUP_RETRY_SEC)
            try:
                with urllib.request.urlopen(req, timeout=60):
                    return
            except (urllib.error.URLError, ConnectionError) as e:
                if not is_starting(e):
                    return
                if isinstance(e, urllib.error.HTTPError):
                    e.close()

    def ask(self, content: list[dict]) -> str:
        response = self._post(self.request_body(content))
        answered = str(response.get("model", "")).removeprefix("models/")
        if answered != self.model:
            raise ModelMismatchError(
                f"指定したモデル {self.model} ではなく {answered or '(不明)'} が答えた。"
                "審査役が入れ替わると報酬の意味が変わるので止める"
            )
        return response["choices"][0]["message"]["content"]
