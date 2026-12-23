import json
from datetime import datetime, timedelta, timezone

import pytest

from src.reward.combine import with_reward
from src.reward.log import append_log, log_path, make_log_record, schema_errors

JST = timezone(timedelta(hours=9))
TS = datetime(2026, 12, 14, 15, 30, 12, tzinfo=JST)


def test_record_is_valid_log(cue, score):
    record = make_log_record(cue, with_reward(score, alpha=0.7), "rollout", episode=10342, ts=TS)

    assert schema_errors(record, "log.schema.json") == []
    assert record["ts"] == "2026-12-14T15:30:12+09:00"
    assert record["episode"] == 10342
    assert record["policy"] == cue["policy"]
    assert record["cue_sheet"] == cue["cue_sheet"]
    assert record["score"]["reward"]["value"] == 0.851


def test_versions_are_copied_for_reproduction(cue, score):
    # 比較実験では、ログに残った版の組み合わせで結果を再現する (docs/architecture.md §9)
    cue["catalog_version"] = "cat-v2"
    record = make_log_record(cue, score, "eval", ts=TS)

    assert record["scoring_version"] == "w-v2"
    assert record["judge_version"] == "judge-v1"
    assert record["catalog_version"] == "cat-v2"
    assert "episode" not in record


def test_judge_version_is_null_without_judge(cue, score):
    del score["llm_judge"]
    assert make_log_record(cue, score, "eval", ts=TS)["judge_version"] is None


def test_mismatched_run_is_rejected(cue, score):
    score["run_id"] = "20261214-153012-ffff"
    with pytest.raises(ValueError, match="run_id"):
        make_log_record(cue, score, "eval", ts=TS)


def test_unknown_phase_is_rejected(cue, score):
    with pytest.raises(ValueError, match="phase"):
        make_log_record(cue, score, "human", ts=TS)


def test_naive_ts_is_rejected(cue, score):
    with pytest.raises(ValueError, match="タイムゾーン"):
        make_log_record(cue, score, "eval", ts=datetime(2026, 12, 14, 15, 30, 12))


def test_default_ts_has_timezone(cue, score):
    record = make_log_record(cue, score, "eval")
    assert datetime.fromisoformat(record["ts"]).tzinfo is not None


def test_log_file_is_named_by_local_date(cue, score):
    # 日本時間で 0 時を過ぎていれば、UTC ではまだ前日でも翌日のファイルに書く
    record = make_log_record(cue, score, "eval", ts=datetime(2026, 12, 15, 0, 30, tzinfo=JST))
    assert log_path(record).name == "20261215.jsonl"


def test_append_log_writes_one_line_per_episode(tmp_path, cue, score):
    for episode in range(3):
        record = make_log_record(cue, with_reward(score), "rollout", episode=episode, ts=TS)
        path = append_log(record, tmp_path)

    assert path == tmp_path / "20261214.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["episode"] for line in lines] == [0, 1, 2]
    assert "静かな立ち上がり" in lines[0]  # 日本語をそのまま書く


def test_append_log_rejects_invalid_score(tmp_path, cue, score):
    score["reward"] = {"rule": 0.924, "llm": None, "alpha": 0.7, "value": 0.9, "source": "real"}
    record = make_log_record(cue, score, "eval", ts=TS)

    with pytest.raises(ValueError, match="/score/reward"):
        append_log(record, tmp_path)
    assert not any(tmp_path.iterdir())  # 検証を通らなければ書かない


def test_append_log_rejects_human_field(tmp_path, cue, score):
    record = make_log_record(cue, score, "eval", ts=TS)
    record["human"] = {"button": "good"}

    with pytest.raises(ValueError, match="human"):
        append_log(record, tmp_path)
