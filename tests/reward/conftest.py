"""報酬・ログのテストで使う cue.json と score.json (examples/ の手書きサンプル)。"""

import json
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _load(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


@pytest.fixture
def cue() -> dict:
    return _load("cue_envelope_example.json")


@pytest.fixture
def score() -> dict:
    """B の rule_eval.py が書き、A の審査役が llm_judge を足した score.json (reward はまだない)。"""
    doc = _load("score_example.json")
    del doc["reward"]
    return doc
