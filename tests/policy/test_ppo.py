"""学習した方策 (POL-03)。sb3-contrib と PyTorch は CI に入れていないので、ないときは飛ばす。"""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")

import gymnasium as gym  # noqa: E402

from src.eval.sample_videos import synth_curves  # noqa: E402
from src.policy.baselines import rule_policy, run_episode  # noqa: E402
from src.policy.env import OBS_DIM, OBS_DIM_BEFORE_DROP, CueSheetEnv  # noqa: E402
from src.policy.plan import make_cue_document  # noqa: E402
from src.policy.ppo import (  # noqa: E402
    PPOPolicy,
    checkpoint_name,
    load_songs,
    make_env,
    new_model,
    policy_info,
)
from src.policy.train_ppo import train  # noqa: E402
from src.policy.validate_cue import validate_cue_document  # noqa: E402
from src.reward.log import schema_errors  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "20261220-120000-a1b2"


@pytest.mark.parametrize("steps, name", [(200_000, "200k"), (4096, "4096"), (0, "0k")])
def test_checkpoint_name(steps, name):
    assert checkpoint_name(steps) == name


def test_policy_info_comes_from_path():
    assert policy_info(Path("models/ppo-v1/200k.zip")) == {
        "algo": "MaskablePPO",
        "version": "ppo-v1",
        "checkpoint": "200k",
    }


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture(scope="module")
def catalog() -> dict:
    return json.loads((ROOT / "catalog" / "clip_catalog.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory, brief, catalog) -> Path:
    """brief.json と curves.json のある曲 2 つと、curves.json のない曲 1 つ。"""
    root = tmp_path_factory.mktemp("data")
    sheet = run_episode(CueSheetEnv(brief, catalog), rule_policy)
    for song_id in ("aaaaaaaaaaaa", "bbbbbbbbbbbb"):
        _write(root / song_id / "brief.json", {**brief, "song_id": song_id})
        _write(root / song_id / "curves.json", synth_curves(sheet, song_id=song_id))
    _write(root / "cccccccccccc" / "brief.json", {**brief, "song_id": "cccccccccccc"})
    return root


@pytest.fixture(scope="module")
def brief() -> dict:
    return json.loads((ROOT / "examples" / "brief_example.json").read_text(encoding="utf-8"))


def test_load_songs_skips_incomplete(data_dir):
    briefs, curves = load_songs(data_dir)
    assert [b["song_id"] for b in briefs] == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]
    assert [c["song_id"] for c in curves] == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]


def test_load_songs_by_id(data_dir):
    briefs, _ = load_songs(data_dir, ["bbbbbbbbbbbb"])
    assert [b["song_id"] for b in briefs] == ["bbbbbbbbbbbb"]
    with pytest.raises(FileNotFoundError, match="cccccccccccc"):
        load_songs(data_dir, ["cccccccccccc"])


def test_make_env_shapes_reward_unless_turned_off(data_dir, catalog):
    briefs, curves = load_songs(data_dir)

    shaped = make_env(briefs, curves, catalog)
    plain = make_env(briefs, curves, catalog, shaping=False)

    assert shaped.potential_fn is not None and shaped.gamma == 0.99
    assert plain.potential_fn is None


@pytest.fixture(scope="module")
def trained(tmp_path_factory, data_dir) -> tuple[Path, Path]:
    """1 回だけ方策を更新する短い学習 (2048 ステップ)。(学習した方策, ログの置き場所) を返す。"""
    out = tmp_path_factory.mktemp("train")
    path = train(
        data_dir,
        ROOT / "catalog" / "clip_catalog.json",
        steps=2048,
        version="ppo-test",
        save_every=1024,
        log_every=10,
        models_dir=out / "models",
        logs_dir=out / "logs",
    )
    return path, out / "logs"


def test_train_saves_checkpoints(trained):
    path, _ = trained
    assert path.name == "2048.zip"
    assert sorted(p.name for p in path.parent.iterdir()) == ["1024.zip", "2048.zip"]


def test_train_writes_rollout_logs(trained):
    _, logs_dir = trained
    lines = [
        json.loads(line) for f in logs_dir.glob("*.jsonl") for line in f.read_text().splitlines()
    ]

    assert lines, "10 エピソードごとに 1 行残るはず"
    for record in lines:
        assert schema_errors(record, "log.schema.json") == []
        assert (record["phase"], record["planner"]) == ("rollout", "rl")
        assert record["policy"]["version"] == "ppo-test"
        assert record["score"]["reward"]["source"] == "proxy"
    assert [r["episode"] for r in lines] == list(range(10, 10 * len(lines) + 1, 10))


def test_train_records_each_run(trained):
    path, logs_dir = trained
    [run_dir] = (logs_dir / "train").iterdir()

    assert run_dir.name.endswith("-ppo-test")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "done"
    assert run["config"]["steps"] == 2048 and run["config"]["shaping"] is True
    assert run["config"]["songs"] == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]
    assert run["final"] == str(path)
    assert run["steps"] == 2048 and run["episodes"] > 0
    assert [Path(p).name for p in run["checkpoints"]] == ["1024.zip", "2048.zip"]

    header = (run_dir / "progress.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"rollout/episode_reward_mean", "rollout/episodes", "time/total_timesteps"} <= set(
        header
    )
    assert "報酬 (直近" in (run_dir / "train.log").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def curves(data_dir) -> dict:
    """examples/brief_example.json の曲 (song_id を変えたもの) の curves.json。"""
    return json.loads((data_dir / "aaaaaaaaaaaa" / "curves.json").read_text(encoding="utf-8"))


def test_trained_policy_writes_valid_cue(trained, brief, catalog, curves):
    path, _ = trained
    song = {**brief, "song_id": curves["song_id"]}
    doc = make_cue_document(song, catalog, "rl", RUN_ID, model_path=path, curves=curves)

    assert validate_cue_document(doc, brief=song, catalog=catalog) == []
    assert doc["policy"] == {"algo": "MaskablePPO", "version": "ppo-test", "checkpoint": "2048"}
    # 確率が最も高い行動を選ぶので、同じ曲なら毎回同じキューシートになる
    again = make_cue_document(song, catalog, "rl", RUN_ID, model_path=path, curves=curves)
    assert again["cue_sheet"] == doc["cue_sheet"]


def test_rl_needs_curves(trained, brief, catalog):
    # 学習したときと同じ観測にするため、curves.json なしでは書かない
    with pytest.raises(ValueError, match="curves.json"):
        make_cue_document(brief, catalog, "rl", RUN_ID, model_path=trained[0])


def test_policy_never_picks_masked_action(trained, brief, catalog, curves):
    # 学習した方策でも、マスクされた行動を選ぶと環境が止める
    policy = PPOPolicy(trained[0])
    env = CueSheetEnv({**brief, "song_id": curves["song_id"]}, catalog, curves=curves)
    env.reset(seed=0, options={"brief_index": 0})
    terminated = False
    while not terminated:
        action = policy(env)
        assert all(mask[a] for mask, a in zip(env.masks(), action, strict=True))
        _, _, terminated, _, _ = env.step(action)


def _untrained(path: Path, env: CueSheetEnv, obs_dim: int) -> Path:
    """観測が obs_dim 次元の、学習していない方策を保存する。"""
    env.observation_space = gym.spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32)
    new_model(env, seed=0).save(path)
    return path


def test_policy_trained_before_drop_outlook_still_works(tmp_path, brief, catalog, curves):
    """観測の末尾に足した分を除いて、前に学習した方策に渡す。"""
    song = {**brief, "song_id": curves["song_id"]}
    path = _untrained(
        tmp_path / "old.zip", CueSheetEnv(song, catalog, curves=curves), OBS_DIM_BEFORE_DROP
    )
    policy = PPOPolicy(path)
    env = CueSheetEnv(song, catalog, curves=curves)
    env.reset(seed=0)

    assert policy.obs_dim == OBS_DIM_BEFORE_DROP < OBS_DIM == len(env.observation())
    expected, _ = policy.model.predict(
        env.observation()[:OBS_DIM_BEFORE_DROP],
        action_masks=env.action_masks(),
        deterministic=True,
    )
    assert policy(env) == expected.tolist()
    assert run_episode(CueSheetEnv(song, catalog, curves=curves), policy)["sections"]


def test_policy_with_unknown_observation_is_rejected(tmp_path, brief, catalog):
    path = _untrained(tmp_path / "older.zip", CueSheetEnv(brief, catalog), 115)
    with pytest.raises(ValueError, match="115 次元"):
        PPOPolicy(path)
