import json
import shutil
from pathlib import Path

import pytest

from src.policy.check_real import order_agreement

ROOT = Path(__file__).resolve().parents[2]


def test_order_agreement_all_agree():
    assert order_agreement([0.9, 0.5, 0.1], [0.8, 0.6, 0.2]) == 1.0


def test_order_agreement_is_json_serializable():
    # numpy の数のままだと、照合の結果を JSON で表示できない
    value = order_agreement([0.9, 0.5, 0.1], [0.8, 0.6, 0.2])
    assert type(value) is float
    assert json.dumps({"ok": value >= 0.7}) == '{"ok": true}'


def test_order_agreement_reversed():
    assert order_agreement([0.9, 0.5, 0.1], [0.1, 0.5, 0.9]) == 0.0


def test_order_agreement_counts_pairs():
    # (0,1) 一致・(0,2) 一致・(1,2) 不一致
    assert order_agreement([0.9, 0.5, 0.4], [0.8, 0.3, 0.4]) == pytest.approx(0.667)


def test_order_agreement_skips_real_ties():
    assert order_agreement([0.5, 0.5, 0.1], [0.4, 0.6, 0.2]) == 1.0
    assert order_agreement([0.5, 0.5], [0.4, 0.6]) is None


@pytest.mark.slow
def test_check_real_end_to_end(tmp_path):
    """学習した方策 → レンダラ → rule_eval.py → 報酬とログ。

    素材 (dataset/clips/) と ffmpeg が要る。
    """
    pytest.importorskip("sb3_contrib")
    if not (ROOT / "dataset" / "clips").is_dir() or shutil.which("ffmpeg") is None:
        pytest.skip("素材 (dataset/clips/) か ffmpeg がない")
    from src.eval.sample_videos import synth_curves
    from src.policy.baselines import rule_policy, run_episode
    from src.policy.check_real import check_real
    from src.policy.env import CueSheetEnv
    from src.policy.train_ppo import train

    catalog_path = ROOT / "catalog" / "clip_catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    brief = json.loads((ROOT / "examples" / "brief_example.json").read_text(encoding="utf-8"))
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    data_dir = tmp_path / "data"
    for song_id in ("aaaaaaaaaaaa", "bbbbbbbbbbbb"):
        (data_dir / song_id).mkdir(parents=True)
        (data_dir / song_id / "brief.json").write_text(json.dumps({**brief, "song_id": song_id}))
        (data_dir / song_id / "curves.json").write_text(
            json.dumps(synth_curves(sheet, song_id=song_id))
        )
    model = train(
        data_dir,
        catalog_path,
        2048,
        log_every=0,
        models_dir=tmp_path / "models",
        logs_dir=tmp_path / "train_logs",
    )

    result = check_real(
        model, data_dir, ["aaaaaaaaaaaa", "bbbbbbbbbbbb"], catalog_path, logs_dir=tmp_path / "logs"
    )

    assert result["n"] == 2
    for run in map(Path, result["runs"]):
        score = json.loads((run / "score.json").read_text(encoding="utf-8"))
        assert score["reward"]["source"] == "real"
        assert not (run / "frames").exists()  # JPEG は消す
    [log_file] = (tmp_path / "logs").iterdir()
    assert len(log_file.read_text(encoding="utf-8").splitlines()) == 2
