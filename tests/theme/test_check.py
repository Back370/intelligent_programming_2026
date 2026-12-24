import json

import pytest

from src.policy.baselines import rule_policy
from src.theme.check import ORDERS_PATH, Screen, grade, summarize
from src.theme.order import translate
from src.theme.prompt import PICK_PROMPT, REFUSAL_PROMPT
from tests.policy.conftest import CLIPS, make_brief, make_section
from tests.theme.test_order import CATALOG, FakeLLM

ORDERS = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))


def _question(use="", avoid=""):
    return {"order": "注文", "use": use, "avoid": avoid}


def _theme(use=(), avoid=()):
    return {"order": "注文", "use": list(use), "avoid": list(avoid)}


def test_grade_compares_with_answer():
    g = grade(_theme(["waves", "neon"], ["figure"]), _question("waves coral", "figure face"))

    assert (g["wrong"], g["caught"], g["false_avoid"]) == (["neon"], True, [])


def test_grade_finds_missed_and_invented_refusals():
    assert grade(_theme(), _question("waves", "figure"))["caught"] is False
    assert grade(_theme(avoid=["red"]), _question("waves"))["false_avoid"] == ["red"]


def test_summarize_counts_each_kind_of_order():
    s = summarize(
        [
            grade(_theme(["waves", "neon"]), _question("waves")),  # 半分だけ合う
            grade(_theme(["neon"]), _question("waves")),  # 合うものが 0 個
            grade(_theme(), _question("waves", "figure")),  # 何も選ばず、断りも落とした
            grade(_theme(["neon"]), _question()),  # 絵の注文ではないのに選んだ
            grade(_theme(), _question()),
        ]
    )

    assert s["precision"] == pytest.approx(0.25)  # 何も選ばなかった注文は、割合には入れない
    assert (s["pictures"], s["missed"]) == (3, 2)
    assert (s["refusals"], s["caught"]) == (1, 0)
    assert (s["others"], s["forced"]) == (2, 1)


def test_orders_do_not_repeat_between_splits_or_in_prompt():
    tune, test = ({q["order"] for q in ORDERS[k]} for k in ("tune", "test"))

    assert not tune & test
    assert not any(order in PICK_PROMPT + REFUSAL_PROMPT for order in tune | test)


def test_every_refusal_in_orders_is_confirmed():
    """断りのある注文は、どれも「断りらしい言葉」に当たり、断りだけの確認 (2 回目) に進む。"""
    for q in ORDERS["tune"] + ORDERS["test"]:
        if q["avoid"]:
            llm = FakeLLM()
            translate(q["order"], CATALOG, llm)
            assert llm.n_asked == 2, q["order"]


def test_screen_measures_share_of_bars_with_given_tags():
    brief = make_brief([make_section("s0", "verse", 0, 15, 0.5)], bpm=120.0)
    n = 16 * 60
    values = {k: [0.5] * n for k in ("kick", "snare", "hihat", "low", "mid", "high", "rms")}
    values |= {k: [0.5] * n for k in ("centroid", "onset")}
    values |= {k: [0] * n for k in ("beats", "downbeats", "beat_phase")}
    curves = {
        "schema_version": "curves-1",
        "song_id": brief["song_id"],
        "fps": 30,
        "n_frames": n,
        "bar_offset_sec": 0.0,
        **values,
    }
    clips = [{**c, "change": c["motion"]} for c in CLIPS]
    screen = Screen([brief], [curves], {"catalog_version": "cat-v1", "clips": clips}, rule_policy)

    plain, ordered = screen.plan(None), screen.plan(_theme(avoid=["geometric"]))

    assert (screen.share(plain, "geometric"), screen.share(plain, "")) == (0.5, 0.0)
    assert screen.share(ordered, "geometric") == 0.0
    assert 0.0 <= screen.score(plain) <= 1.0
