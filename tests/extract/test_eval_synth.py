"""eval_synth.py の採点と、extract_params.merge_same_labels のテスト。librosa は使わない。"""

from src.extract.eval_synth import boundary_f, true_bar_labels, true_boundaries
from src.extract.extract_params import merge_same_labels


def test_merge_same_labels_joins_split_build():
    spans = [(0, 8), (8, 12), (12, 16), (16, 32)]
    labels = ["intro", "build", "build", "drop"]
    assert merge_same_labels(spans, labels) == (
        [(0, 8), (8, 16), (16, 32)],
        ["intro", "build", "drop"],
    )


def test_merge_same_labels_keeps_different_labels():
    spans = [(0, 4), (4, 8)]
    labels = ["intro", "drop"]
    assert merge_same_labels(spans, labels) == (spans, labels)


def test_truth_from_layout():
    layout = (("intro", 2), ("drop", 3), ("outro", 1))
    assert true_bar_labels(layout) == ["intro", "intro", "drop", "drop", "drop", "outro"]
    assert true_boundaries(layout) == [2, 5]


def test_boundary_f():
    assert boundary_f([8, 16], [8, 16]) == 1.0
    assert boundary_f([8, 16], [9, 16]) == 1.0  # 1 小節のずれは当たり
    assert boundary_f([8, 16], []) == 0.0
    assert round(boundary_f([8, 16], [8, 12, 16]), 3) == 0.8  # 余分な変わり目が 1 つ
