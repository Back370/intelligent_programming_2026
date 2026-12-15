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
