import json
from pathlib import Path

import pytest

from src.theme.order import catalog_tags, describe, load_theme, match_tag, translate, write_theme
from src.theme.prompt import PICK_PROMPT, make_messages

CATALOG = {
    "catalog_version": "cat-v1",
    "clips": [
        {"id": "sea_01", "tags": ["waves", "cyan"]},
        {"id": "sea_02", "tags": ["bubbles"]},
        {"id": "dance_01", "tags": ["figure", "neon"]},
        {"id": "stars_01", "tags": ["stars"]},
    ],
}


class FakeLLM:
    """決めた答えを返す偽の LLM。refused は、断りだけを聞いたときの答え。"""

    model = "fake"

    def __init__(self, use=(), avoid=(), refused=()):
        self.pick = {"image": "海、波", "use": list(use), "avoid": list(avoid)}
        self.refusal = {"refused": "人", "avoid": list(refused)}
        self.n_asked = 0

    def ask(self, messages, schema):
        self.n_asked += 1
        return self.pick if "use" in schema["properties"] else self.refusal


@pytest.fixture
def catalog_path(tmp_path) -> Path:
    path = tmp_path / "clip_catalog.json"
    path.write_text(json.dumps(CATALOG), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "word, tag",
    [("waves", "waves"), ("Wave", "waves"), (" bubbles ", "bubbles"), ("figures", "figure")],
)
def test_match_tag_absorbs_case_and_plural(word, tag):
    assert match_tag(word, catalog_tags(CATALOG)) == tag


def test_match_tag_does_not_guess():
    assert match_tag("ocean", catalog_tags(CATALOG)) is None


def test_translate_drops_words_outside_catalog():
    llm = FakeLLM(use=["ocean", "wave", "waves", "Bubbles", "Fish"], avoid=["people", "figure"])

    theme = translate(" 海っぽく。人は出さないで ", CATALOG, llm)

    assert (theme["order"], theme["use"]) == ("海っぽく。人は出さないで", ["waves", "bubbles"])
    assert theme["avoid"] == ["figure"]
    assert theme["translator"]["dropped"] == ["ocean", "fish"]
    assert theme["translator"]["model"] == "fake"


def test_translate_takes_refusals_from_both_answers():
    """合うタグと一緒に聞いた答えが断りを書き落としても、断りだけを聞いた答えから拾う。"""
    llm = FakeLLM(use=["waves", "stars"], avoid=["neon"], refused=["figure", "stars"])

    theme = translate("海っぽく。人と星とネオンはなしで", CATALOG, llm)

    assert (theme["use"], theme["avoid"]) == (["waves"], ["figure", "stars", "neon"])


@pytest.mark.parametrize(
    "order, n_asked",
    [
        ("道路をずっと走っていく映像", 1),
        ("snow in monochrome", 1),
        ("海っぽく。人は出さないで", 2),
        ("ピンク以外で", 2),
        ("人物はNG", 2),
        ("waves, no people", 2),
    ],
)
def test_refusal_is_asked_only_when_order_seems_to_refuse(order, n_asked):
    """断りの言葉がないのに聞くと、頼まれた物を断りと答えることがある。"""
    llm = FakeLLM(use=["waves"], refused=["figure"])

    theme = translate(order, CATALOG, llm)

    assert (llm.n_asked, theme["avoid"]) == (n_asked, ["figure"] if n_asked == 2 else [])


def test_avoid_wins_over_use():
    theme = translate("ネオンはなしで", CATALOG, FakeLLM(use=["neon", "stars"], avoid=["neon"]))

    assert (theme["use"], theme["avoid"]) == (["stars"], ["neon"])


def test_translate_rejects_empty_order():
    with pytest.raises(ValueError, match="注文が空"):
        translate("  ", CATALOG, FakeLLM())


def test_messages_have_order_and_all_tags():
    user = make_messages(PICK_PROMPT, "海っぽく", catalog_tags(CATALOG))[-1]["content"]

    assert "海っぽく" in user
    assert all(tag in user for tag in catalog_tags(CATALOG))


def test_write_theme_saves_and_shows_what_was_picked(tmp_path, catalog_path, capsys):
    path = write_theme("海っぽく", catalog_path, tmp_path / "run", FakeLLM(use=["waves", "sea"]))

    assert path == tmp_path / "run" / "theme.json"
    assert load_theme(path, CATALOG)["use"] == ["waves"]
    err = capsys.readouterr().err
    assert "waves (素材 1 本)" in err and "素材にない語: sea" in err


def test_describe_tells_when_nothing_matched():
    theme = translate("かっこよく", CATALOG, FakeLLM(use=["cool"]))

    assert "合うタグなし" in describe(theme, CATALOG)


def test_load_theme_accepts_hand_written_file_and_rejects_unknown_tag(tmp_path):
    theme = {
        "schema_version": "theme-1",
        "order": "手で書いた注文",
        "use": ["waves"],
        "avoid": [],
        "catalog_version": "cat-v1",
        "translator": None,
    }
    path = tmp_path / "theme.json"
    path.write_text(json.dumps(theme), encoding="utf-8")
    assert load_theme(path, CATALOG) == theme

    path.write_text(json.dumps({**theme, "use": ["wavs"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="wavs"):
        load_theme(path, CATALOG)
