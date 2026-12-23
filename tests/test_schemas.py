"""schemas/ のスキーマそのものと、examples/ の手書きサンプルを確かめる (docs/ci_lint.md §5.2)。"""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parent.parent
SCHEMAS = ROOT / "schemas"
EXAMPLES = ROOT / "examples"

# サンプル → それを検証するスキーマ。サンプルを足したらここにも足す
EXAMPLE_TO_SCHEMA = {
    "cue_sheet_example.json": "cue_sheet.schema.json",
    "cue_envelope_example.json": "cue_envelope.schema.json",
    "log_example.json": "log.schema.json",
    "score_example.json": "score.schema.json",
    "brief_example.json": "brief.schema.json",
    "curves_example.json": "curves.schema.json",
    "clip_catalog_example.json": "clip_catalog.schema.json",
    "frames_example.json": "frame.schema.json",
    "theme_example.json": "theme.schema.json",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validator(schema_name: str) -> Draft202012Validator:
    # スキーマどうしの参照 (例: cue_envelope → cue_sheet) を $id で解決する
    registry = Registry().with_resources(
        (schema["$id"], Resource.from_contents(schema))
        for schema in map(load, SCHEMAS.glob("*.schema.json"))
    )
    return Draft202012Validator(load(SCHEMAS / schema_name), registry=registry)


@pytest.mark.parametrize("path", sorted(SCHEMAS.glob("*.json")), ids=lambda p: p.name)
def test_schema_is_valid(path):
    schema = load(path)
    Draft202012Validator.check_schema(schema)
    assert schema["$id"] == path.name


@pytest.mark.parametrize("example, schema", EXAMPLE_TO_SCHEMA.items())
def test_example_matches_schema(example, schema):
    validator(schema).validate(load(EXAMPLES / example))


def test_every_example_has_a_schema():
    assert {p.name for p in EXAMPLES.glob("*.json")} <= set(EXAMPLE_TO_SCHEMA)


def _is_valid(schema_name: str, doc: dict) -> bool:
    return validator(schema_name).is_valid(doc)


def test_cue_envelope_rejects_unknown_planner():
    doc = load(EXAMPLES / "cue_envelope_example.json")
    doc["planner"] = "llm"
    assert not _is_valid("cue_envelope.schema.json", doc)


def test_cue_envelope_rejects_old_version():
    doc = load(EXAMPLES / "cue_envelope_example.json")
    doc["schema_version"] = "cue-envelope-1"
    assert not _is_valid("cue_envelope.schema.json", doc)


def test_cue_envelope_allows_baseline_without_checkpoint():
    doc = load(EXAMPLES / "cue_envelope_example.json")
    doc["planner"] = "random"
    doc["policy"] = {"algo": "random", "version": "random-v1", "checkpoint": None}
    assert _is_valid("cue_envelope.schema.json", doc)


def test_log_rejects_human_field():
    # log-3 で human (M5GO のボタン評価) を削除した (2026-12-14 決定)
    doc = load(EXAMPLES / "log_example.json")
    doc["human"] = {"button": "good"}
    assert not _is_valid("log.schema.json", doc)


@pytest.mark.parametrize("ts", ["2026-12-14 15:30:12", "2026-12-14T15:30:12"])
def test_log_requires_timezone_in_ts(ts):
    doc = load(EXAMPLES / "log_example.json")
    doc["ts"] = ts
    assert not _is_valid("log.schema.json", doc)


def test_log_allows_null_judge_version_for_rule_only():
    doc = load(EXAMPLES / "log_example.json")
    doc["judge_version"] = None
    assert _is_valid("log.schema.json", doc)


def test_score_allows_rule_eval_output_without_a_fields():
    # rule_eval.py (B) が書いた直後は llm_judge と reward がまだない
    doc = load(EXAMPLES / "score_example.json")
    del doc["llm_judge"], doc["reward"]
    assert _is_valid("score.schema.json", doc)


def test_score_allows_rule_only_reward_without_llm():
    # α = 1 (ルールのみ) なら LLM 評価なしで報酬を出せる
    doc = load(EXAMPLES / "score_example.json")
    del doc["llm_judge"]
    doc["reward"] = {"rule": 0.924, "llm": None, "alpha": 1.0, "value": 0.924, "source": "real"}
    assert _is_valid("score.schema.json", doc)


def test_score_rejects_missing_llm_when_mixed():
    doc = load(EXAMPLES / "score_example.json")
    doc["reward"]["llm"] = None
    assert not _is_valid("score.schema.json", doc)


def test_score_allows_missing_llm_when_gate_failed():
    # 門番を通らなかった案は審査役に見せなくてよい (報酬は 0)
    doc = load(EXAMPLES / "score_example.json")
    del doc["llm_judge"]
    doc["hard_ok"] = doc["pass"] = False
    doc["reward"].update(llm=None, value=0.0)
    assert _is_valid("score.schema.json", doc)


@pytest.mark.parametrize("field, value", [("source", "human"), ("value", 1.2), ("alpha", -0.1)])
def test_score_rejects_bad_reward(field, value):
    doc = load(EXAMPLES / "score_example.json")
    doc["reward"][field] = value
    assert not _is_valid("score.schema.json", doc)


def test_score_rejects_unknown_judge_criteria():
    # LLM には、ルールで測れない 3 項目だけを聞く (docs/architecture.md §5.2 対策 1)
    doc = load(EXAMPLES / "score_example.json")
    doc["llm_judge"]["criteria"]["sync"] = 0.5
    assert not _is_valid("score.schema.json", doc)


@pytest.mark.parametrize("key", ["sync", "reactivity", "flash_max"])
def test_score_rejects_section_without_breakdown(key):
    # sections は rule_eval.py が全区間について内訳を書く
    doc = load(EXAMPLES / "score_example.json")
    del doc["sections"][0][key]
    assert not _is_valid("score.schema.json", doc)


@pytest.mark.parametrize("key", ["hit_recall", "cuts", "cut_allow"])
def test_score_rejects_bar_without_breakdown(key):
    doc = load(EXAMPLES / "score_example.json")
    del doc["timeline"][0][key]
    assert not _is_valid("score.schema.json", doc)


def test_score_rejects_reactivity_outside_correlation_range():
    doc = load(EXAMPLES / "score_example.json")
    doc["sections"][0]["reactivity"]["kick"] = 1.5
    assert not _is_valid("score.schema.json", doc)


@pytest.mark.parametrize("label", ["chorus", "Drop", ""])
def test_brief_rejects_unknown_section_label(label):
    doc = load(EXAMPLES / "brief_example.json")
    doc["sections"][0]["label"] = label
    assert not _is_valid("brief.schema.json", doc)


@pytest.mark.parametrize("key", ["energy", "low", "high", "brightness", "density"])
def test_brief_rejects_value_outside_unit(key):
    doc = load(EXAMPLES / "brief_example.json")
    doc["sections"][0][key] = 1.2
    assert not _is_valid("brief.schema.json", doc)


def test_brief_rejects_other_time_signature():
    doc = load(EXAMPLES / "brief_example.json")
    doc["time_signature"] = "3/4"
    assert not _is_valid("brief.schema.json", doc)


def test_curves_rejects_driver_outside_unit():
    doc = load(EXAMPLES / "curves_example.json")
    doc["kick"][0] = 1.5
    assert not _is_valid("curves.schema.json", doc)


def test_curves_rejects_beat_flag_other_than_0_or_1():
    doc = load(EXAMPLES / "curves_example.json")
    doc["beats"][0] = 0.5
    assert not _is_valid("curves.schema.json", doc)


def test_curves_rejects_other_fps():
    # キューシートの global.fps と同じ 30 に固定する
    doc = load(EXAMPLES / "curves_example.json")
    doc["fps"] = 60
    assert not _is_valid("curves.schema.json", doc)


def test_curves_rejects_beat_phase_of_1():
    # 拍の頭は 0。1 は次の拍の頭なので 0 と書く
    doc = load(EXAMPLES / "curves_example.json")
    doc["beat_phase"][0] = 1.0
    assert not _is_valid("curves.schema.json", doc)


def test_curves_rejects_negative_bar_offset():
    # 最初の小節の頭より前 (弱起や無音) は 0 番の小節に含めるので、頭の時刻は 0 以上
    doc = load(EXAMPLES / "curves_example.json")
    doc["bar_offset_sec"] = -0.2
    assert not _is_valid("curves.schema.json", doc)


def test_catalog_requires_credit_for_cc_by():
    doc = load(EXAMPLES / "clip_catalog_example.json")
    doc["clips"][0].update(license="CC BY 4.0", credit=None)
    assert not _is_valid("clip_catalog.schema.json", doc)


def test_catalog_allows_cc0_without_credit():
    doc = load(EXAMPLES / "clip_catalog_example.json")
    doc["clips"][0].update(license="CC0", credit=None)
    assert _is_valid("clip_catalog.schema.json", doc)


@pytest.mark.parametrize("field", ["license", "source"])
def test_catalog_requires_license_and_source(field):
    doc = load(EXAMPLES / "clip_catalog_example.json")
    doc["clips"][0][field] = ""
    assert not _is_valid("clip_catalog.schema.json", doc)


def test_catalog_rejects_unknown_category():
    # 方策の観測はカテゴリの one-hot なので、決めた 8 種類以外は受け付けない
    doc = load(EXAMPLES / "clip_catalog_example.json")
    doc["clips"][0]["category"] = "fire"
    assert not _is_valid("clip_catalog.schema.json", doc)


def test_catalog_categories_match_policy():
    from src.policy.actions import CATEGORIES

    schema = load(SCHEMAS / "clip_catalog.schema.json")
    assert schema["$defs"]["clip"]["properties"]["category"]["enum"] == list(CATEGORIES)


def test_catalog_allows_flash_above_1():
    # flash は 1 秒あたりの回数なので 1 を超えてよい
    doc = load(EXAMPLES / "clip_catalog_example.json")
    doc["clips"][0]["flash"] = 2.5
    assert _is_valid("clip_catalog.schema.json", doc)


def test_frames_rejects_other_fps():
    doc = load(EXAMPLES / "frames_example.json")
    doc["fps"] = 15
    assert not _is_valid("frame.schema.json", doc)


@pytest.mark.parametrize(
    "file", ["000000.jpg", "frames/0.jpg", "frames/000000.png", "/abs/000000.jpg"]
)
def test_frames_rejects_unexpected_file_path(file):
    doc = load(EXAMPLES / "frames_example.json")
    doc["frames"][0]["file"] = file
    assert not _is_valid("frame.schema.json", doc)


@pytest.mark.parametrize("quality", [0, 101])
def test_frames_rejects_quality_out_of_range(quality):
    doc = load(EXAMPLES / "frames_example.json")
    doc["jpeg_quality"] = quality
    assert not _is_valid("frame.schema.json", doc)


def test_theme_allows_hand_written_order_without_translator():
    # LLM を使わずに手で書いた注文 (translator は null) も受け付ける
    doc = load(EXAMPLES / "theme_example.json")
    doc["translator"] = None
    assert _is_valid("theme.schema.json", doc)


@pytest.mark.parametrize("field, value", [("order", ""), ("use", "waves"), ("avoid", ["a", "a"])])
def test_theme_rejects_bad_fields(field, value):
    doc = load(EXAMPLES / "theme_example.json")
    doc[field] = value
    assert not _is_valid("theme.schema.json", doc)
