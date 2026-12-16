import random

import numpy as np

from src.policy.baselines import HOLD_BARS, RandomPolicy, rule_policy, run_episode
from src.policy.env import CueSheetEnv
from src.policy.validate_cue import validate_cue_sheet
from tests.policy.conftest import CLIPS, make_brief, make_section, random_brief


def chosen_clips(sheet: dict) -> dict[str, list[dict]]:
    clips = {c["id"]: c for c in CLIPS}
    return {sec["id"]: [clips[cue["clip"]] for cue in sec["cues"]] for sec in sheet["sections"]}


def test_rule_policy_picks_more_motion_for_higher_energy():
    """エネルギーの高い区間ほど、motion の大きい素材を選ぶ (docs/testing.md §2.1)。"""
    energies = [0.05, 0.3, 0.5, 0.7, 0.95]
    brief = make_brief(
        [make_section(f"s{i}", "verse", 8 * i, 8 * i + 7, e) for i, e in enumerate(energies)]
    )

    sheet = run_episode(CueSheetEnv(brief, [dict(c) for c in CLIPS]), rule_policy)

    motions = [np.mean([c["motion"] for c in cs]) for cs in chosen_clips(sheet).values()]
    assert motions == sorted(motions)
    assert motions[-1] - motions[0] > 0.5


def test_rule_policy_prefers_label_categories(brief, catalog):
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)

    by_section = chosen_clips(sheet)
    assert {c["category"] for c in by_section["s2"]} <= {"laser", "strobe", "glitch"}  # drop
    assert {c["category"] for c in by_section["s3"]} <= {"kaleidoscope", "particles"}  # break


def test_rule_policy_holds_clip_then_switches(catalog):
    brief = make_brief([make_section("s0", "drop", 0, 23, 0.9)])

    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)

    clips = [cue["clip"] for cue in sheet["sections"][0]["cues"]]
    hold = HOLD_BARS // 4
    assert clips[:hold] == [clips[0]] * hold
    assert clips[hold] != clips[0]


def test_baselines_pass_validation_on_random_songs(catalog):
    for i in range(100):
        brief = random_brief(random.Random(i))
        for policy in (RandomPolicy(seed=i), rule_policy):
            sheet = run_episode(CueSheetEnv(brief, catalog), policy, seed=i)

            assert validate_cue_sheet(sheet, brief=brief, catalog=catalog) == []


def test_random_policy_is_reproducible_with_seed(brief, catalog):
    sheets = [
        run_episode(CueSheetEnv(brief, catalog), RandomPolicy(seed=3), seed=3) for _ in range(2)
    ]

    assert sheets[0] == sheets[1]
