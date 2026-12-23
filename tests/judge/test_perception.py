import json
import math

import pytest

from src.judge import perception
from src.judge.perception import clear_pair_accuracy, spearman, summarize
from tests.judge.test_logprobs import response


def test_spearman_uses_ranks_and_ties():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 1000]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(spearman([1, 2, 3], [2, 2, 2]))


def test_clear_pair_accuracy_counts_only_clearly_different_pairs():
    measured = [1.0, 1.5, 4.0]  # 1.0 と 1.5 の組は 2 倍未満なので数えない
    answered = [2, 1, 2]

    acc, n = clear_pair_accuracy(measured, answered)

    # (1.0, 4.0): 同じ数字で 0.5、(1.5, 4.0): 正解で 1
    assert n == 2 and acc == pytest.approx(0.75)


def test_ask_window_reads_answer_and_expected_values(tmp_path):
    class Fake:
        def ask_json(self, content):
            assert [p["type"] for p in content] == ["text", "video_url", "text"]
            r = response(
                [('{"motion": ', {}), ("4", {"4": 0.5, "3": 0.5}), (', "brightness": ', {}),
                 ("2", {"2": 1.0}), ("}", {})]
            )  # fmt: skip
            return {"motion": 4, "brightness": 2}, r

    video = tmp_path / "v.mp4"
    video.write_bytes(b"mp4")

    row = perception.ask_window(Fake(), video)

    assert row == {"motion": 4, "brightness": 2, "motion_exp": 3.5, "brightness_exp": 2.0}


def test_summarize_reports_correlation_per_measure():
    rows = [
        {"flow": f, "diff": f / 10, "luma": y, "motion": m, "motion_exp": m + 0.1,
         "brightness": b, "brightness_exp": None}
        for f, y, m, b in [(0.001, 0.2, 1, 2), (0.004, 0.5, 3, 3), (0.01, 0.8, 5, 4)]
    ]  # fmt: skip

    s = summarize(rows)

    assert s["windows"] == 3
    assert s["motion~flow"] == {"spearman": 1.0, "clear_pairs": 3, "clear_pair_accuracy": 1.0}
    assert "motion_exp~diff" in s and "brightness_exp~luma" not in s  # 確率がない列は飛ばす
    assert s["motion_counts"] == {"1": 1, "2": 0, "3": 1, "4": 0, "5": 1}
    json.dumps(s)


@pytest.mark.slow
def test_measure_sees_moving_frames_faster(tmp_path):
    """cv2 で測る (CI では動かさない)。"""
    Image = pytest.importorskip("PIL.Image")
    import numpy as np

    def make(run, step):
        d = tmp_path / run / "frames"
        d.mkdir(parents=True)
        for i in range(30):
            a = np.zeros((240, 320, 3), np.uint8)
            x = (i * step) % 280
            a[100:140, x : x + 40] = 255
            Image.fromarray(a).save(d / f"{i:06d}.jpg")
        return {"fps": 30, "frames": [{"file": f"frames/{i:06d}.jpg"} for i in range(30)]}

    slow = perception.measure(tmp_path / "slow", make("slow", 1), 0, 1)
    fast = perception.measure(tmp_path / "fast", make("fast", 8), 0, 1)

    assert fast["flow"] > 2 * slow["flow"] and fast["diff"] > slow["diff"]
