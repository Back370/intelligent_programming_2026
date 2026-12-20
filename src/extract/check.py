"""B の出力ファイル (brief / curves / frames / score のルール部分) をスキーマで検査する。

スキーマで書けないつじつま (区間が隙間なく並ぶ、配列の長さがそろう) もここで確かめる。
出力する JSON はすべてスキーマで検証し、合わないファイルは次の処理に渡さない (docs/testing.md §0)。
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "schemas"

CURVE_KEYS: tuple[str, ...] = (
    "beats",
    "downbeats",
    "kick",
    "snare",
    "hihat",
    "low",
    "mid",
    "high",
    "rms",
    "centroid",
    "onset",
    "beat_phase",
)
"""curves.json のフレームごとの配列。"""


@lru_cache(maxsize=1)
def _registry() -> Registry:
    resources = []
    for path in SCHEMAS_DIR.glob("*.schema.json"):
        schema = json.loads(path.read_text(encoding="utf-8"))
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return Registry().with_resources(resources)


def schema_errors(doc: dict, schema_id: str) -> list[str]:
    """doc が schemas/<schema_id> に合わない点の一覧 (合えば空)。"""
    validator = Draft202012Validator(_registry().contents(schema_id), registry=_registry())
    errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
    return [f"/{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errors]


def brief_errors(brief: dict) -> list[str]:
    """brief.json の検査。スキーマと、区間が曲の頭から n_bars まで隙間なく並ぶか。"""
    errors = schema_errors(brief, "brief.schema.json")
    if errors:
        return errors
    expected = 0
    for i, sec in enumerate(brief["sections"]):
        start, end = sec["bars"]
        if sec["id"] != f"s{i}":
            errors.append(f"sections[{i}].id は s{i}: {sec['id']}")
        if start != expected:
            errors.append(f"sections[{i}] は小節 {expected} から始まるはず: {start}")
        if end < start:
            errors.append(f"sections[{i}].bars の終わりが始まりより前: {sec['bars']}")
        if sec["end_sec"] < sec["start_sec"]:
            errors.append(f"sections[{i}] の end_sec が start_sec より前")
        expected = end + 1
    if expected != brief["n_bars"]:
        errors.append(f"区間は小節 {brief['n_bars'] - 1} で終わるはず: {expected - 1}")
    if not math.isclose(brief["bar_sec"], 240 / brief["bpm"], abs_tol=2e-3):
        errors.append(f"bar_sec は 240 / bpm: {brief['bar_sec']} (bpm {brief['bpm']})")
    return errors


def curves_errors(curves: dict) -> list[str]:
    """curves.json の検査。スキーマと、配列の長さがすべて ceil(duration_sec × fps) か。"""
    errors = schema_errors(curves, "curves.schema.json")
    if errors:
        return errors
    n = math.ceil(round(curves["duration_sec"] * curves["fps"], 6))
    if curves["n_frames"] != n:
        errors.append(f"n_frames は ceil(duration_sec × fps) = {n}: {curves['n_frames']}")
    for key in CURVE_KEYS:
        if len(curves[key]) != curves["n_frames"]:
            errors.append(f"{key} の長さが n_frames と違う: {len(curves[key])}")
    return errors


def song_errors(brief: dict, curves: dict) -> list[str]:
    """同じ曲の brief.json と curves.json が食い違っていないか。"""
    errors = []
    if brief["song_id"] != curves["song_id"]:
        errors.append(f"song_id が違う: {brief['song_id']} / {curves['song_id']}")
    if not math.isclose(brief["duration_sec"], curves["duration_sec"], abs_tol=1e-3):
        errors.append("duration_sec が違う")
    if curves["bar_offset_sec"] >= brief["bar_sec"]:
        errors.append(f"bar_offset_sec は bar_sec 未満: {curves['bar_offset_sec']}")
    n_bars = math.ceil(
        round((brief["duration_sec"] - curves["bar_offset_sec"]) / brief["bar_sec"], 6)
    )
    if abs(brief["n_bars"] - n_bars) > 1:
        errors.append(f"n_bars は ceil((duration_sec - bar_offset_sec) / bar_sec) = {n_bars}")
    return errors
