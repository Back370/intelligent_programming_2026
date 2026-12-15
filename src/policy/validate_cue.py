"""キューシートの構成の検査 (門番の「構成」)。

行動マスクで守るはずの制約が、出力したキューシートで本当に守られているかを念のため確かめる
(docs/architecture.md §6.1)。項目の形は schemas/cue_sheet.schema.json で、スキーマでは
書けない区間・小節・素材のつじつまをここで確かめる。

- 区間は曲の頭から隙間なく並び、曲の終わり (n_bars) でちょうど終わる
- cue は区間の頭から隙間なく並ぶ (切替は必ず小節の頭)
- 素材はその区間の候補 (candidates) から選ぶ
- 同じ素材は最低 2 小節続ける
- 切替方 none は「前と同じ素材を続ける」ときと曲の最初だけに使う

使い方:
    python -m src.policy.validate_cue data/<song_id>/<run_id>/cue.json \\
        [--brief data/<song_id>/brief.json] [--catalog catalog/clip_catalog.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "schemas"
MIN_HOLD_BARS = 2


@lru_cache(maxsize=1)
def _registry() -> Registry:
    resources = []
    for path in SCHEMAS_DIR.glob("*.schema.json"):
        schema = json.loads(path.read_text(encoding="utf-8"))
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return Registry().with_resources(resources)


def _schema_errors(doc: dict, schema_id: str) -> list[str]:
    schema = _registry().contents(schema_id)
    validator = Draft202012Validator(schema, registry=_registry())
    errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))
    return [f"/{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errors]


def _catalog_ids(catalog: list | dict) -> set[str]:
    """clip_catalog.json の素材の id を集める。

    素材の一覧そのものか、{"clips": [...]} の形を受け付ける。
    """
    clips = catalog["clips"] if isinstance(catalog, dict) else catalog
    return {clip["id"] for clip in clips}


def _check_layout(sheet: dict) -> list[str]:
    """区間と cue が曲の頭から終わりまで隙間なく並んでいるか、素材が候補内か。"""
    errors = []
    next_bar = 0
    for sec in sheet["sections"]:
        sid, (start, end) = sec["id"], sec["bars"]
        if start > end:
            errors.append(f"{sid}: bars の開始が終了より後ろ ({sec['bars']})")
            continue
        if start != next_bar:
            errors.append(
                f"{sid}: 前の区間の次の小節 {next_bar} から始まっていない ({sec['bars']})"
            )
        next_bar = end + 1

        cue_bar = start
        for k, cue in enumerate(sec["cues"]):
            where = f"{sid}.cues[{k}]"
            if cue["bar"] != cue_bar:
                errors.append(
                    f"{where}: 小節 {cue_bar} から始まるはずが {cue['bar']} (隙間か重なり)"
                )
            cue_bar = cue["bar"] + cue["n_bars"]
            if cue["clip"] not in sec["candidates"]:
                errors.append(f"{where}: 素材 {cue['clip']} が区間の候補にない")
        if cue_bar != end + 1:
            errors.append(
                f"{sid}: cue が小節 {cue_bar} で終わり、区間の終わり {end + 1} と合わない"
            )

    n_bars = sheet["global"]["n_bars"]
    if next_bar != n_bars:
        errors.append(f"区間が小節 {next_bar} で終わり、曲の小節数 n_bars={n_bars} と合わない")
    return errors


def _check_switches(sheet: dict) -> list[str]:
    """切替方の使い方と、同じ素材を最低 2 小節続けているか。区間をまたいで曲全体で見る。"""
    errors = []
    cues = [
        (f"{sec['id']}.cues[{k}]", cue)
        for sec in sheet["sections"]
        for k, cue in enumerate(sec["cues"])
    ]

    prev_clip = None
    run_where, run_clip, run_bars = None, None, 0
    runs = []  # (始まりの場所, 素材, 小節数)
    for where, cue in cues:
        transition = cue["transition"]["type"]
        same = cue["clip"] == prev_clip
        if prev_clip is None and transition != "none":
            errors.append(f"{where}: 曲の最初の cue の切替方は none にする ({transition})")
        elif prev_clip is not None and same and transition != "none":
            errors.append(f"{where}: 同じ素材 {cue['clip']} を続けるのに切替方が {transition}")
        elif prev_clip is not None and not same and transition == "none":
            errors.append(
                f"{where}: 素材が {prev_clip} から {cue['clip']} に変わるのに切替方が none"
            )

        if same:
            run_bars += cue["n_bars"]
        else:
            if run_clip is not None:
                runs.append((run_where, run_clip, run_bars))
            run_where, run_clip, run_bars = where, cue["clip"], cue["n_bars"]
        prev_clip = cue["clip"]
    if run_clip is not None:
        runs.append((run_where, run_clip, run_bars))

    if sheet["global"]["n_bars"] >= MIN_HOLD_BARS:
        for where, clip, bars in runs:
            if bars < MIN_HOLD_BARS:
                errors.append(
                    f"{where}: 素材 {clip} が {bars} 小節で切り替わる (最低 {MIN_HOLD_BARS} 小節)"
                )
    return errors


def _check_against_brief(sheet: dict, brief: dict) -> list[str]:
    """曲全体の値と区間の区切りが brief.json と同じか。"""
    errors = []
    g = sheet["global"]
    if g["n_bars"] != brief["n_bars"]:
        errors.append(f"global.n_bars={g['n_bars']} が brief の {brief['n_bars']} と違う")
    for key in ("bpm", "bar_sec"):
        if not math.isclose(g[key], brief[key], abs_tol=1e-3):
            errors.append(f"global.{key}={g[key]} が brief の {brief[key]} と違う")

    ours = [(s["id"], s["label"], list(s["bars"])) for s in sheet["sections"]]
    theirs = [(s["id"], s["label"], list(s["bars"])) for s in brief["sections"]]
    if ours != theirs:
        errors.append(f"区間の id・label・bars が brief と違う: {ours} != {theirs}")
    return errors


def validate_cue_sheet(
    sheet: dict, brief: dict | None = None, catalog: list | dict | None = None
) -> list[str]:
    """キューシート (version 1.0) を検査し、見つかった問題を文章のリストで返す。空なら合格。

    brief と catalog を渡すと、区間の区切りと候補の素材がそれらと合うかも確かめる。
    """
    errors = _schema_errors(sheet, "cue_sheet.schema.json")
    if errors:
        return errors  # 形が崩れていると以下の検査が読めないので、ここで止める

    errors += _check_layout(sheet)
    errors += _check_switches(sheet)
    if brief is not None:
        errors += _check_against_brief(sheet, brief)
    if catalog is not None:
        known = _catalog_ids(catalog)
        for sec in sheet["sections"]:
            for clip in sec["candidates"]:
                if clip not in known:
                    errors.append(f"{sec['id']}: 候補の素材 {clip} が素材カタログにない")
    return errors


def validate_cue_document(
    doc: dict, brief: dict | None = None, catalog: list | dict | None = None
) -> list[str]:
    """cue.json (cue-envelope-2) かキューシートそのものを検査する。"""
    if "schema_version" not in doc:
        return validate_cue_sheet(doc, brief, catalog)

    errors = _schema_errors(doc, "cue_envelope.schema.json")
    if errors:
        return errors
    if brief is not None and doc["song_id"] != brief["song_id"]:
        errors.append(f"song_id={doc['song_id']} が brief の {brief['song_id']} と違う")
    return errors + validate_cue_sheet(doc["cue_sheet"], brief, catalog)


def _load(path: Path | None):
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="キューシートの構成を検査する")
    parser.add_argument("cue", type=Path, help="cue.json かキューシートの JSON")
    parser.add_argument("--brief", type=Path, help="brief.json (区間の区切りも照らし合わせる)")
    parser.add_argument("--catalog", type=Path, help="clip_catalog.json (候補の素材も確かめる)")
    args = parser.parse_args(argv)

    errors = validate_cue_document(_load(args.cue), _load(args.brief), _load(args.catalog))
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f"NG: {len(errors)} 件", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
