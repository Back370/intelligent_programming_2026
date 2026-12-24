import json

import pytest

from src.reward.record import main, record_run

RUN_ID = "20261214-153012-a1b2"


@pytest.fixture
def run_dir(tmp_path, cue, score):
    path = tmp_path / "data" / cue["song_id"] / RUN_ID
    path.mkdir(parents=True)
    (path / "cue.json").write_text(json.dumps(cue, ensure_ascii=False), encoding="utf-8")
    (path / "score.json").write_text(json.dumps(score, ensure_ascii=False), encoding="utf-8")
    return path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_reward_is_written_to_score_and_log(tmp_path, run_dir):
    score_path, log_file = record_run(run_dir, "eval", alpha=0.7, logs_dir=tmp_path / "logs")

    score = _read(score_path)
    assert score["reward"] == {
        "rule": 0.924,
        "llm": 0.68,
        "alpha": 0.7,
        "value": 0.851,
        "source": "real",
    }
    [line] = log_file.read_text(encoding="utf-8").splitlines()
    record = json.loads(line)
    assert (record["phase"], record["run_id"]) == ("eval", RUN_ID)
    assert record["score"] == score


def test_rule_only_run_by_default(tmp_path, run_dir):
    score_path, log_file = record_run(run_dir, "eval", logs_dir=tmp_path / "logs")

    assert _read(score_path)["reward"]["value"] == 0.924
    assert json.loads(log_file.read_text(encoding="utf-8"))["score"]["reward"]["llm"] is None


def test_slow_drop_is_penalized(tmp_path, run_dir):
    cue = _read(run_dir / "cue.json")
    for section in cue["cue_sheet"]["sections"]:
        if section["label"] == "drop":
            for c in section["cues"]:
                c["speed"] = 0.5
    (run_dir / "cue.json").write_text(json.dumps(cue), encoding="utf-8")

    score_path, _ = record_run(run_dir, "eval", alpha=1.0, logs_dir=tmp_path / "logs")
    score = _read(score_path)
    assert score["total"] == 0.924  # ルール評価の点は変えない
    assert (score["reward"]["penalty"], score["reward"]["value"]) == (0.15, 0.774)


def test_nothing_is_written_when_log_is_invalid(tmp_path, run_dir):
    score_before = (run_dir / "score.json").read_text(encoding="utf-8")
    cue = _read(run_dir / "cue.json")
    cue["planner"] = "llm"  # log-3 にない方策
    (run_dir / "cue.json").write_text(json.dumps(cue), encoding="utf-8")

    with pytest.raises(ValueError, match="/planner"):
        record_run(run_dir, "eval", logs_dir=tmp_path / "logs")
    assert (run_dir / "score.json").read_text(encoding="utf-8") == score_before
    assert not (tmp_path / "logs").exists()


def test_cli(tmp_path, run_dir, capsys):
    logs_dir = tmp_path / "logs"
    args = ["--phase", "rollout", "--source", "proxy", "--episode", "7", "--logs-dir"]
    main([str(run_dir), *args, str(logs_dir)])

    score_path, log_file = capsys.readouterr().out.split()
    assert score_path == str(run_dir / "score.json")
    record = _read(logs_dir / log_file.rsplit("/", 1)[-1])
    assert (record["episode"], record["score"]["reward"]["source"]) == (7, "proxy")
