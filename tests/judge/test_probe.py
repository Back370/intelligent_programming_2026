import base64
import json
import subprocess
from pathlib import Path

import pytest

from src.judge import probe
from src.judge.probe import (
    ask_v2,
    judge_v2,
    plan_inverted,
    summarize,
    window_text,
    windows,
)
from src.policy.validate_cue import validate_cue_document
from tests.policy.conftest import CLIPS, make_brief, make_section

RUN_A, RUN_B = "20261221-150000-0001", "20261221-150000-0002"


def test_windows_split_song_into_equal_parts():
    parts = windows(165.3)

    assert len(parts) == 6
    assert parts[0][0] == 0 and parts[-1][1] == pytest.approx(165.3)
    assert {round(e - s, 3) for s, e in parts} == {round(165.3 / 6, 3)}
    assert windows(10.0) == [(0.0, 10.0)]


def test_window_text_lists_sections_from_window_start():
    s0 = {**make_section("s0", "break", 0, 3, 0.1), "start_sec": 0.0, "end_sec": 8.0}
    s1 = {**make_section("s1", "drop", 4, 19, 0.9), "start_sec": 8.0, "end_sec": 40.0}

    text = window_text({"sections": [s0, s1]}, 5.0, 35.0)

    assert "0〜3 秒: ブレイク (静か)、エネルギー 0.10" in text
    assert "3〜30 秒: ドロップ (最も盛り上がる)、エネルギー 0.90" in text


class FakeV2:
    """理由を先に書いた答えを返す偽の審査役。first_bias なら必ず先に見せた案 (A) を選ぶ。"""

    model = "fake"

    def __init__(self, better=RUN_A, first_bias=False):
        self.better, self.first_bias = better, first_bias
        self.contents = []

    def ask(self, content):
        self.contents.append(content)
        if self.first_bias:
            return json.dumps({"reason": "A が良い", "winner": "A"})
        i = next(k for k, p in enumerate(content) if p.get("text") == "0 秒目 A:")
        shown_a = base64.b64decode(content[i + 1]["image_url"]["url"].split(",", 1)[1]).decode()
        return json.dumps({"reason": "理由", "winner": "A" if shown_a == self.better else "B"})


@pytest.fixture
def pair(tmp_path, monkeypatch) -> dict:
    """60 秒の曲 (区間 2 つ) と 2 案。音声の切り出しと 2×2 のコマ作りは偽物にする。"""
    song = tmp_path / "3f2a9c1b7d4e"
    sections = [
        {**make_section("s0", "break", 0, 7, 0.1), "start_sec": 0.0, "end_sec": 16.0},
        {**make_section("s1", "drop", 8, 29, 0.9), "start_sec": 16.0, "end_sec": 60.0},
    ]
    brief = {**make_brief(sections), "duration_sec": 60.0}
    song.mkdir()
    (song / "brief.json").write_text(json.dumps(brief), encoding="utf-8")
    for run in (RUN_A, RUN_B):
        (song / run).mkdir()
        (song / run / "frames.json").write_text(json.dumps({"fps": 30, "frames": []}))
        (song / run / "grid.jpg").write_bytes(run.encode())

    monkeypatch.setattr(probe, "to_wav16k", lambda audio, cache: audio)
    monkeypatch.setattr(probe, "audio_window", lambda wav, s, e, cache: wav)
    monkeypatch.setattr(probe, "grid_image", lambda run_dir, doc, sec: run_dir / "grid.jpg")
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF....WAVE")
    return {"song_dir": str(song), "a": RUN_A, "b": RUN_B, "audio": str(audio), "kind": "obvious"}


def test_judge_v2_interleaves_a_and_b_each_second(pair, tmp_path):
    client = FakeV2()

    judge_v2(client, pair, tmp_path / "cache")

    first = client.contents[0]
    labels = [p["text"] for p in first if p["type"] == "text" and "秒目" in p["text"]]
    assert labels[:4] == ["0 秒目 A:", "0 秒目 B:", "1 秒目 A:", "1 秒目 B:"]
    assert len(labels) == 2 * 30  # 60 秒の曲を 30 秒ずつ 2 つに切る
    assert sum(p["type"] == "input_audio" for p in first) == 1
    assert "ブレイク" in first[2]["text"] and "ドロップ" in first[2]["text"]


def test_judge_v2_swaps_order_and_scores_a(pair, tmp_path):
    result = judge_v2(FakeV2(better=RUN_A), pair, tmp_path / "cache")

    assert len(result["windows"]) == 2
    assert all(w["first"] == w["second"] == "A" for w in result["windows"])
    assert result["score_a"] == 1.0


def test_first_position_bias_becomes_split_and_tie(pair, tmp_path):
    result = judge_v2(FakeV2(first_bias=True), pair, tmp_path / "cache")

    assert all(w["winner"] == "tie" for w in result["windows"])
    assert result["score_a"] == 0.5
    summary = summarize([{**pair, "method": "v2", **result}])
    assert summary["v2/obvious"] == {"windows": 2, "split": 2, "first_pick": 2}


def test_summarize_counts_right_and_wrong_by_kind():
    def window(first, second):
        return {"first": first, "second": second, "winner": first if first == second else "tie"}

    results = [
        {"method": "v2", "kind": "obvious", "windows": [window("A", "A"), window("B", "B")]},
        {"method": "v2", "kind": "identical", "windows": [window("tie", "tie"), window("B", "A")]},
    ]

    summary = summarize(results)

    assert summary["v2/obvious"] == {"windows": 2, "right": 1, "wrong": 1}
    assert summary["v2/identical"] == {"windows": 2, "right": 1, "split": 1, "first_pick": 0}


def test_ask_v2_retries_until_answer_has_winner():
    class Client:
        model = "fake"
        answers = [
            "not json",
            json.dumps({"reason": "r"}),
            json.dumps({"reason": "r", "winner": "B"}),
        ]

        def ask(self, content):
            return self.answers.pop(0)

    assert ask_v2(Client(), []) == {"winner": "B", "reason": "r"}


def test_grid_image_puts_four_frames_of_the_second(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    run_dir = tmp_path / RUN_A
    (run_dir / "frames").mkdir(parents=True)
    frames = []
    for i in range(60):  # 30fps で 2 秒。フレーム番号を赤の濃さにする
        name = f"frames/{i:06d}.jpg"
        Image.new("RGB", (64, 48), (i * 4, 0, 0)).save(run_dir / name, quality=95)
        frames.append({"i": i, "file": name})

    out = probe.grid_image(run_dir, {"fps": 30, "frames": frames}, 1)

    with Image.open(out) as im:
        assert im.size == (320, 240)
        reds = [im.getpixel((x, y))[0] for y in (60, 180) for x in (80, 240)]
    expected = [i * 4 for i in (30, 38, 45, 52)]  # 1 秒目の 0・0.25・0.5・0.75 秒
    assert reds == pytest.approx(expected, abs=6)


def test_plan_inverted_writes_valid_cue(tmp_path):
    brief = make_brief(
        [make_section("s0", "break", 0, 7, 0.1), make_section("s1", "drop", 8, 23, 0.9)]
    )
    catalog = {"catalog_version": "cat-v1", "clips": [dict(c) for c in CLIPS]}
    (tmp_path / "brief.json").write_text(json.dumps(brief))
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))

    path = plan_inverted(tmp_path / "brief.json", tmp_path / RUN_A, tmp_path / "catalog.json")

    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    assert doc["planner"] == "rule" and doc["policy"]["algo"] == "inverted"
    assert validate_cue_document(doc, brief=brief, catalog=catalog) == []


def test_usage_log_records_tokens_per_request(monkeypatch):
    def fake_post(self, body):
        return {"usage": {"prompt_tokens": 5300, "completion_tokens": 50}}

    monkeypatch.setattr(probe.OpenAICompatClient, "_post", fake_post)
    client = probe.V2Client("http://x/v1", "m")
    client.usage_log = []

    client._post({"messages": []})

    (row,) = client.usage_log
    assert row["prompt_tokens"] == 5300 and row["completion_tokens"] == 50
    assert set(row) == {"at", "sec", "prompt_tokens", "completion_tokens", "request_mb"}


class FakeV3:
    """動画を 2 本受け取り、better の案の動画を選ぶ偽の審査役。"""

    model = "fake"

    def __init__(self, better=RUN_A):
        self.better = better
        self.contents = []

    def ask(self, content):
        self.contents.append(content)
        videos = [p for p in content if p["type"] == "video_url"]
        shown_a = base64.b64decode(videos[0]["video_url"]["url"].split(",", 1)[1]).decode()
        return json.dumps({"reason": "理由", "winner": "A" if shown_a == self.better else "B"})


def test_judge_v3_passes_a_and_b_as_videos(pair, tmp_path, monkeypatch):
    def fake_video(run_dir, doc, start, end):
        path = run_dir / f"{start:.0f}.mp4"
        path.write_bytes(run_dir.name.encode())
        return path

    monkeypatch.setattr(probe, "video_window", fake_video)
    client = FakeV3(better=RUN_B)

    result = probe.judge_v3(client, pair, tmp_path / "cache")

    first = client.contents[0]
    assert [p["type"] for p in first].count("video_url") == 2
    assert first[0]["type"] == "text" and first[1]["type"] == "input_audio"
    assert first[1 + 2]["text"].startswith("A の映像")
    assert first[-1]["text"] == probe.QUESTION_V2
    # 順番を入れ替えても B を選ぶので、a から見て負け
    assert len(result["windows"]) == 2 and result["score_a"] == 0.0


def test_v3_client_uses_video_prompt():
    body = probe.V3Client("http://x/v1", "m").request_body([])
    assert body["messages"][0]["content"] == probe.SYSTEM_PROMPT_V3
    assert body["response_format"]["json_schema"]["schema"] == probe.VERDICT_SCHEMA_V2


@pytest.mark.slow
def test_video_window_encodes_window_at_video_fps(tmp_path):
    """ffmpeg で作る (CI では動かさない)。"""
    Image = pytest.importorskip("PIL.Image")

    run = tmp_path / "run"
    (run / "frames").mkdir(parents=True)
    for i in range(90):  # 30fps で 3 秒
        Image.new("RGB", (32, 24), (i, 0, 0)).save(run / "frames" / f"{i:06d}.jpg")
    doc = {"fps": 30, "frames": [{"file": f"frames/{i:06d}.jpg"} for i in range(90)]}

    # 終わりのコマより手前で切る (後ろのコマまで入れてしまわない)
    out = probe.video_window(run, doc, 1.0, 2.0)

    probe_out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames",
         "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert int(probe_out.stdout.strip()) == probe.VIDEO_FPS
