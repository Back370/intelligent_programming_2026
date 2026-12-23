import base64
import json

import pytest

from src.judge import probe, probe_prob
from src.judge.probe_prob import judge_compare, judge_points, summarize, winner_only
from tests.judge.test_logprobs import response
from tests.policy.conftest import make_brief, make_section

RUN_A, RUN_B = "20261221-150000-0001", "20261221-150000-0002"


def shown(part: dict) -> str:
    """偽の動画の中身 (= 案の run_id)。"""
    return base64.b64decode(part["video_url"]["url"].split(",", 1)[1]).decode()


class FakeComparer:
    """better の案を確率 p で選ぶ。first_bias の分だけ、先に見せた案 (A) に上乗せする。"""

    model = "fake"

    def __init__(self, better=RUN_A, p=0.7, first_bias=0.0):
        self.better, self.p, self.first_bias = better, p, first_bias
        self.contents = []

    def ask_json(self, content):
        self.contents.append(content)
        a_run = shown(next(p for p in content if p["type"] == "video_url"))
        p_a = (self.p if a_run == self.better else 1 - self.p) + self.first_bias
        p_a = min(max(p_a, 0.0), 1.0)
        winner = "A" if p_a >= 0.5 else "B"
        r = response([('{"winner": "', {}), (winner, {"A": p_a, "B": 1 - p_a}), ('"}', {})])
        return {"winner": winner}, r


class FakeScorer:
    """案ごとに決めた点数 (と確率) を返す。"""

    model = "fake"

    def __init__(self, probs: dict[str, dict[str, float]]):
        self.probs = probs
        self.asked = []

    def ask_json(self, content):
        run = shown(next(p for p in content if p["type"] == "video_url"))
        self.asked.append(run)
        probs = self.probs[run]
        best = max(probs, key=probs.get)
        return {"score": int(best)}, response([('{"score": ', {}), (best, probs), ("}", {})])


@pytest.fixture
def pair(tmp_path, monkeypatch) -> dict:
    """60 秒の曲と 2 案。音声と動画は、中身が run_id の偽物にする。"""
    song = tmp_path / "3f2a9c1b7d4e"
    sections = [{**make_section("s0", "drop", 0, 29, 0.9), "start_sec": 0.0, "end_sec": 60.0}]
    song.mkdir()
    (song / "brief.json").write_text(json.dumps({**make_brief(sections), "duration_sec": 60.0}))
    for run in (RUN_A, RUN_B):
        (song / run).mkdir()
        (song / run / "frames.json").write_text(json.dumps({"fps": 30, "frames": []}))
        (song / run / "video.mp4").write_bytes(run.encode())
    for mod in (probe, probe_prob):
        monkeypatch.setattr(mod, "to_wav16k", lambda audio, cache: audio)
        monkeypatch.setattr(mod, "audio_window", lambda wav, s, e, cache: wav)
        monkeypatch.setattr(mod, "video_window", lambda run_dir, doc, s, e: run_dir / "video.mp4")
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF....WAVE")
    return {"song_dir": str(song), "a": RUN_A, "b": RUN_B, "audio": str(audio), "kind": "obvious"}


def test_judge_compare_cancels_first_position_bias(pair, tmp_path):
    client = FakeComparer(p=0.6, first_bias=0.3)

    rows = judge_compare(client, pair, tmp_path / "cache", probe.v3_content)

    # 答えの文字は 2 回とも先に見せた案 (割れる) だが、確率の平均では a が勝つ
    assert len(rows) == 2 and all(r["first"] == "A" and r["second"] == "A" for r in rows)
    assert rows[0]["p1"] == pytest.approx(0.9) and rows[0]["p2"] == pytest.approx(0.3)
    assert rows[0]["pref_a"] == pytest.approx(0.6) and rows[0]["bias"] == pytest.approx(0.3)


def test_judge_points_scores_each_run_once(pair, tmp_path):
    client = FakeScorer({RUN_A: {"4": 0.5, "5": 0.5}, RUN_B: {"2": 1.0}})

    rows = judge_points(client, pair, tmp_path / "cache")

    assert client.asked == [RUN_A, RUN_B, RUN_A, RUN_B]
    assert rows[0]["exp_a"] == pytest.approx(4.5) and rows[0]["diff"] == pytest.approx(2.5)

    same = {**pair, "b": RUN_A, "kind": "identical"}
    client.asked.clear()
    judge_points(client, same, tmp_path / "cache")
    assert client.asked == [RUN_A, RUN_A]  # 同じ案は範囲ごとに 1 回だけ聞く


def test_sbs_content_puts_a_left_and_b_right(pair, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        probe_prob,
        "side_by_side",
        lambda song_dir, left, right, s, e: (
            calls.append((left, right)) or song_dir / left / "video.mp4"
        ),
    )
    client = FakeComparer()

    judge_compare(client, pair, tmp_path / "cache", probe_prob.sbs_content)

    assert calls[:2] == [(RUN_A, RUN_B), (RUN_B, RUN_A)]
    assert any("左が A、右が B" in p.get("text", "") for p in client.contents[0])


def test_winner_only_replaces_answer_format():
    prompt = winner_only(probe.SYSTEM_PROMPT_V3)
    assert "reason" not in prompt and prompt.endswith('{"winner": "A" | "B" | "tie"}\n')
    assert prompt.startswith(probe.SYSTEM_PROMPT_V3.split("答えは")[0])


def test_summarize_counts_hard_and_prob_answers():
    results = [
        {
            "method": "lp3",
            "kind": "obvious",
            "windows": [
                {"first": "A", "second": "A", "pref_a": 0.6, "bias": 0.3},  # 2 回とも先の案
                {"first": "A", "second": "B", "pref_a": 0.45, "bias": 0.0},  # 2 回とも a
            ],
        },
        {
            "method": "lp3",
            "kind": "identical",
            "windows": [{"first": "tie", "second": "tie", "pref_a": 0.52, "bias": 0.1}],
        },
        {
            "method": "pt3",
            "kind": "obvious",
            "windows": [{"score_a": 4, "score_b": 4, "diff": 0.4}],
        },
    ]

    s = summarize(results)

    assert s["lp3/obvious"] == {
        "windows": 2,
        "hard_split": 1,
        "hard_right": 1,
        "pref_right": 1,
        "pref_wrong": 1,
        "margin_mean": pytest.approx(0.025),
        "bias_mean": pytest.approx(0.15),
    }
    assert s["lp3/identical"]["pref_right"] == 1 and s["lp3/identical"]["hard_right"] == 1
    assert s["pt3/obvious"]["hard_tie"] == 1 and s["pt3/obvious"]["pref_right"] == 1
