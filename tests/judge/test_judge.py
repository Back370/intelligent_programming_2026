import base64
import io
import json
import os
import socket
import urllib.error
from pathlib import Path

import pytest

from src.judge import client as client_mod
from src.judge.client import ModelMismatchError, OpenAICompatClient, sample_frames
from src.judge.judge import (
    VerdictFormatError,
    ask_verdict,
    compare,
    judge_song,
    make_llm_judge,
    parse_verdict,
)
from src.judge.prompt import CRITERIA, VIDEO_A, VIDEO_B, judge_version, prompt_text
from src.reward.log import schema_errors

ROOT = Path(__file__).resolve().parents[2]
MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
RUNS = ["20261220-120000-aaaa", "20261220-120000-bbbb", "20261220-120000-cccc"]


def verdict(winner: str, reason: str = "理由") -> str:
    return json.dumps(
        {"winner": winner, "criteria": dict.fromkeys(CRITERIA, winner), "reason": reason}
    )


def _video_owner(content: list[dict], label: str) -> str:
    """映像 A / B の最初のコマの中身 (案の run_id を書いた偽の JPEG) を読む。"""
    i = next(k for k, p in enumerate(content) if p.get("text") == label)
    url = content[i + 1]["image_url"]["url"]
    return base64.b64decode(url.split(",", 1)[1]).decode()


class FakeClient:
    """好きな案の順位を持ち、上位の案を選ぶ偽の審査役。first_bias なら必ず A を選ぶ。"""

    def __init__(self, ranking=RUNS, first_bias=False, answers=None):
        self.model = MODEL
        self.ranking = list(ranking)
        self.first_bias = first_bias
        self.answers = list(answers or [])
        self.calls = 0

    def ask(self, content):
        self.calls += 1
        if self.answers:
            return self.answers.pop(0)
        if self.first_bias:
            return verdict("A")
        a, b = _video_owner(content, VIDEO_A), _video_owner(content, VIDEO_B)
        return verdict("A" if self.ranking.index(a) < self.ranking.index(b) else "B")


@pytest.fixture
def song_dir(tmp_path) -> Path:
    """3 案 (frames.json は 2 秒ぶん 60 コマ) と score.json のある曲。"""
    song = tmp_path / "3f2a9c1b7d4e"
    score = json.loads((ROOT / "examples" / "score_example.json").read_text(encoding="utf-8"))
    del score["llm_judge"], score["reward"]
    for run in RUNS:
        d = song / run
        (d / "frames").mkdir(parents=True)
        frames = []
        for i in range(60):
            name = f"frames/{i:06d}.jpg"
            (d / name).write_bytes(run.encode())
            frames.append({"i": i, "t_sec": round(i / 30, 3), "file": name, "bytes": 1})
        doc = {"schema_version": "frame-1", "fps": 30, "frames": frames}
        (d / "frames.json").write_text(json.dumps(doc), encoding="utf-8")
        (d / "score.json").write_text(json.dumps({**score, "run_id": run}), encoding="utf-8")
    return song


@pytest.fixture
def audio(tmp_path) -> Path:
    path = tmp_path / "song.wav"
    path.write_bytes(b"RIFF....WAVE")
    return path


def _frames(song_dir, run):
    return sample_frames(song_dir / run / "frames.json")


# ── プロンプトと答えの形 ──────────────────────────────────────


def test_judge_version_changes_with_prompt(monkeypatch):
    version = judge_version(MODEL)
    assert version == f"{version[:8]}@{MODEL}" and len(version.split("@")[0]) == 8
    monkeypatch.setattr("src.judge.prompt.QUESTION", "別の問い")
    assert judge_version(MODEL) != version
    assert "別の問い" in prompt_text()


def test_parse_verdict_accepts_code_fence():
    assert parse_verdict("```json\n" + verdict("B") + "\n```")["winner"] == "B"


@pytest.mark.parametrize(
    "text",
    [
        "A のほうが良い",
        json.dumps({"winner": "C", "criteria": dict.fromkeys(CRITERIA, "A"), "reason": ""}),
        json.dumps({"winner": "A", "criteria": {"mood_fit": "A"}, "reason": ""}),
        json.dumps(
            {"winner": "A", "criteria": dict.fromkeys((*CRITERIA, "sync"), "A"), "reason": ""}
        ),
    ],
)
def test_parse_verdict_rejects_bad_format(text):
    with pytest.raises(VerdictFormatError):
        parse_verdict(text)


def test_bad_format_is_asked_again():
    client = FakeClient(answers=["わかりません", verdict("B")])
    assert ask_verdict(client, [])["winner"] == "B"
    assert client.calls == 2


def test_gives_up_after_retries():
    client = FakeClient(answers=["だめ"] * 3)
    with pytest.raises(VerdictFormatError):
        ask_verdict(client, [], retries=2)
    assert client.calls == 3


# ── 2 回聞いて比べる ─────────────────────────────────────────


def test_sample_frames_one_per_second(song_dir):
    frames = _frames(song_dir, RUNS[0])
    assert [p.name for p in frames] == ["000000.jpg", "000030.jpg"]


def test_compare_asks_both_orders(song_dir, audio):
    client = FakeClient()
    result = compare(client, audio, _frames(song_dir, RUNS[1]), _frames(song_dir, RUNS[0]))

    assert client.calls == 2
    assert result["winner"] == "B"  # 2 つめに渡した RUNS[0] が上位
    assert result["criteria"] == dict.fromkeys(CRITERIA, "B")
    assert result["order_consistent"]


def test_order_bias_becomes_tie(song_dir, audio):
    # docs/testing.md §2.1 JDG-01: 順番を入れ替えて結果が割れたら tie
    client = FakeClient(first_bias=True)
    result = compare(client, audio, _frames(song_dir, RUNS[0]), _frames(song_dir, RUNS[1]))

    assert result["winner"] == "tie"
    assert result["criteria"] == dict.fromkeys(CRITERIA, "tie")
    assert not result["order_consistent"]


def test_content_has_audio_and_both_videos(song_dir, audio):
    client = FakeClient()
    seen = []
    client.ask = lambda content: seen.append(content) or verdict("tie")
    compare(client, audio, _frames(song_dir, RUNS[0]), _frames(song_dir, RUNS[1]))

    kinds = [p["type"] for p in seen[0]]
    assert kinds.count("input_audio") == 1
    assert kinds.count("image_url") == 4  # 2 秒 × 1 コマ × 2 案
    assert _video_owner(seen[0], VIDEO_A) == _video_owner(seen[1], VIDEO_B) == RUNS[0]


# ── 勝率と score.json ────────────────────────────────────────


def test_llm_judge_is_win_rate():
    win = {"winner": "A", "criteria": dict.fromkeys(CRITERIA, "A"), "reasons": ["良い", "良い"]}
    tie = {"winner": "tie", "criteria": dict.fromkeys(CRITERIA, "tie"), "reasons": ["", ""]}
    judge = make_llm_judge([(win, "A"), (tie, "B"), (win, "B")], "abcd1234@m")

    assert judge["score"] == pytest.approx(0.5)  # 勝ち 1・引き分け 0.5・負け 0
    assert judge["criteria"] == dict.fromkeys(CRITERIA, 0.5)
    assert (judge["mode"], judge["judge_version"], judge["reason"]) == (
        "pairwise",
        "abcd1234@m",
        "良い",
    )


def test_judge_song_writes_llm_judge_and_pairs(song_dir, audio):
    judged = judge_song(song_dir, audio, FakeClient())

    assert [judged[r]["score"] for r in RUNS] == [1.0, 0.5, 0.0]
    for run in RUNS:
        score = json.loads((song_dir / run / "score.json").read_text(encoding="utf-8"))
        assert score["llm_judge"] == judged[run]
        assert schema_errors(score, "score.schema.json") == []
    lines = (song_dir / "judge.jsonl").read_text(encoding="utf-8").splitlines()
    assert [(json.loads(x)["run_a"], json.loads(x)["run_b"]) for x in lines] == [
        (RUNS[0], RUNS[1]),
        (RUNS[0], RUNS[2]),
        (RUNS[1], RUNS[2]),
    ]


def test_judge_song_needs_two_runs(song_dir, audio):
    with pytest.raises(ValueError, match="2 つ以上"):
        judge_song(song_dir, audio, FakeClient(), run_ids=RUNS[:1])


# ── モデルの呼び出し ─────────────────────────────────────────


def _fake_response(model: str, content: str) -> dict:
    return {"model": model, "choices": [{"message": {"content": content}}]}


def test_client_returns_answer(monkeypatch):
    client = OpenAICompatClient("http://localhost:8000/v1/", MODEL, api_key="")
    sent = []
    monkeypatch.setattr(
        client, "_post", lambda body: sent.append(body) or _fake_response(MODEL, "ok")
    )

    assert client.ask([{"type": "text", "text": "hi"}]) == "ok"
    body = sent[0]
    assert (body["model"], body["temperature"]) == (MODEL, 0.0)
    assert body["messages"][0]["role"] == "system"
    assert body["response_format"]["json_schema"]["name"] == "verdict"


def test_client_without_structured_output():
    body = OpenAICompatClient("http://x/v1", MODEL, structured=False).request_body([])
    assert "response_format" not in body


def test_client_stops_when_model_changes(monkeypatch):
    # docs/testing.md §2.1 JDG-01: 応答のモデルの版が指定と違えば止まる
    client = OpenAICompatClient("http://x/v1", "gemini-3.5-flash")
    monkeypatch.setattr(client, "_post", lambda body: _fake_response("gemini-3.6-flash", "{}"))
    with pytest.raises(ModelMismatchError, match="gemini-3.6-flash"):
        client.ask([])


def test_client_accepts_models_prefix(monkeypatch):
    client = OpenAICompatClient("http://x/v1", "gemini-3.5-flash")
    monkeypatch.setattr(
        client, "_post", lambda body: _fake_response("models/gemini-3.5-flash", "ok")
    )
    assert client.ask([]) == "ok"


class _FakeHTTP:
    """urlopen の代わり。POST (審査) と GET /models (起動の確認) の答えを順に返す。

    posts・gets の要素が int なら HTTP エラー、例外ならそれを投げる。尽きたら答えを返す。
    """

    def __init__(self, posts=(), gets=()):
        self.posts, self.gets = list(posts), list(gets)
        self.calls = []

    def __call__(self, req, timeout):
        method = req.get_method()
        self.calls.append(method)
        queue = self.posts if method == "POST" else self.gets
        if queue:
            err = queue.pop(0)
            if isinstance(err, int):
                raise urllib.error.HTTPError(req.full_url, err, "error", {}, io.BytesIO(b"{}"))
            raise err
        return io.BytesIO(json.dumps(_fake_response(MODEL, "ok")).encode())


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)


@pytest.mark.parametrize(
    "starting_error",
    [503, urllib.error.URLError(BrokenPipeError(32, "Broken pipe")), ConnectionResetError()],
)
def test_client_waits_while_server_is_starting(monkeypatch, no_sleep, starting_error):
    # Modal のサーバーは、止まった状態からの問い合わせに 503 を返すか、接続を切る。
    # 重い本文を送り直さず、GET /models で起動を待ってから 1 回だけ送り直す
    fake = _FakeHTTP(posts=[starting_error], gets=[503, 503])
    monkeypatch.setattr(client_mod.urllib.request, "urlopen", fake)
    client = OpenAICompatClient("http://x/v1", MODEL, api_key="k")
    assert client.ask([]) == "ok"
    assert fake.calls == ["POST", "GET", "GET", "GET", "POST"]


def test_client_gives_up_after_startup_wait(monkeypatch, no_sleep):
    fake = _FakeHTTP(posts=[503] * 5, gets=[503] * 5)
    monkeypatch.setattr(client_mod.urllib.request, "urlopen", fake)
    client = OpenAICompatClient("http://x/v1", MODEL, api_key="k", startup_wait=0)
    with pytest.raises(urllib.error.HTTPError, match="503"):
        client.ask([])
    assert fake.calls == ["POST"]


def test_client_does_not_retry_other_errors(monkeypatch):
    fake = _FakeHTTP(posts=[401])
    monkeypatch.setattr(client_mod.urllib.request, "urlopen", fake)
    client = OpenAICompatClient("http://x/v1", MODEL, api_key="wrong")
    with pytest.raises(urllib.error.HTTPError, match="401"):
        client.ask([])
    assert fake.calls == ["POST"]


def test_is_starting():
    assert client_mod.is_starting(urllib.error.URLError(socket.gaierror(8, "nodename")))
    assert not client_mod.is_starting(urllib.error.URLError(TimeoutError()))
    assert not client_mod.is_starting(ValueError())


def test_audio_format_is_checked(tmp_path):
    path = tmp_path / "song.aiff"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="形式"):
        client_mod.audio_part(path)


@pytest.mark.llm
def test_real_model_answers_in_format(tmp_path):
    """本物のモデルに 1 組 (黒い映像と白い映像) を聞き、決めた形で答えるかを確かめる。

    JUDGE_BASE_URL・JUDGE_MODEL・JUDGE_AUDIO (曲の音声) を設定して `pytest -m llm` で動かす。
    """
    base_url, model = os.environ.get("JUDGE_BASE_URL"), os.environ.get("JUDGE_MODEL")
    audio_path = os.environ.get("JUDGE_AUDIO")
    if not (base_url and model and audio_path):
        pytest.skip("JUDGE_BASE_URL・JUDGE_MODEL・JUDGE_AUDIO が設定されていない")
    image = pytest.importorskip("PIL.Image")
    frames = {}
    for name, color in (("black", 0), ("white", 255)):
        frames[name] = [tmp_path / f"{name}{i}.jpg" for i in range(5)]
        for path in frames[name]:
            image.new("RGB", (320, 240), (color,) * 3).save(path, quality=70)
    client = OpenAICompatClient(base_url, model)
    result = compare(client, Path(audio_path), frames["black"], frames["white"])
    assert result["winner"] in ("A", "B", "tie")
