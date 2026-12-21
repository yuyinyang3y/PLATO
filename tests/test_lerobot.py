"""Local LeRobot fixtures covering episode boundaries, shared shards and cameras."""

import json
import pickle
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from plato.data.dataset import load_dataset
from plato.data.temporal_sampler import BlockSampler
from plato.data.transforms import policy_vectors

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def build_fixture(root, version="v3.0", video=False, metadata=True):
    root.mkdir(exist_ok=True)
    meta = root / "meta"
    meta.mkdir()
    v3 = version == "v3.0"
    data = (
        "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        if v3
        else "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    )
    videos = (
        "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        if v3
        else "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )
    cam = "observation.images.head"
    features = {
        k: {"dtype": "float32"}
        for k in [
            "observation.state",
            "action",
            "episode_index",
            "task_index",
            "timestamp",
        ]
    }
    features[cam] = {"dtype": "video" if video else "image"}
    info = dict(
        codebase_version=version,
        total_episodes=2,
        chunks_size=1000,
        fps=10,
        features=features,
        splits={"train": "0:2", "test": "1:2"},
        data_path=data,
        video_path=videos,
    )
    (meta / "info.json").write_text(json.dumps(info))
    bounds = dict(min=[-1.0] * 7, max=[1.0] * 7)
    (meta / "stats.json").write_text(json.dumps({"observation.state": bounds}))
    episodes = []
    rows = []
    images = []
    for i in range(2):
        ep = dict(episode_index=i, length=6)
        ep.update(
            {
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": 6 * i,
                "dataset_to_index": 6 * (i + 1),
            }
        )
        pre = f"videos/{cam}/"
        ep.update(
            {
                pre + "chunk_index": 0,
                pre + "file_index": 0,
                pre + "from_timestamp": i * 0.6,
                pre + "to_timestamp": (i + 1) * 0.6,
            }
        )
        episodes.append(ep)
        for j in range(6):
            row = {
                "episode_index": i,
                "task_index": i,
                "frame_index": j,
                "timestamp": j / 10,
                "observation.state": [j / 10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2],
                "action": [10 * i + j] * 7,
            }
            image = Image.new("RGB", (16, 16), (20 * (6 * i + j),) * 3)
            images.append(image)
            if not video:
                buf = BytesIO()
                image.save(buf, format="PNG")
                row[cam] = {"bytes": buf.getvalue(), "path": None}
            rows.append(row)
        if not v3:
            save(root / data.format(episode_chunk=0, episode_index=i), rows[-6:])
    if v3:
        save(root / data.format(chunk_index=0, file_index=0), rows)
        if metadata:
            save(meta / "episodes/chunk-000/file-000.parquet", episodes)
        save(
            meta / "tasks.parquet",
            [{"__index_level_0__": str(i), "task_index": i} for i in [1, 0]],
        )
    else:
        for key, items in [
            ("episodes", episodes),
            ("tasks", [dict(task_index=i, task=str(i)) for i in range(2)]),
        ]:
            (meta / (key + ".jsonl")).write_text(
                "".join(json.dumps(item) + "\n" for item in items)
            )
    if video:
        av = pytest.importorskip("av")
        for i in range(1 if v3 else 2):
            dest = root / videos.format(
                video_key=cam,
                chunk_index=0,
                file_index=0,
                episode_chunk=0,
                episode_index=i,
            )
            dest.parent.mkdir(exist_ok=True, parents=True)
            with av.open(str(dest), "w") as container:
                stream = container.add_stream("mpeg4", rate=10)
                stream.width = stream.height = 16
                stream.pix_fmt = "yuv420p"
                for im in images if v3 else images[i * 6 : i * 6 + 6]:
                    for packet in stream.encode(av.VideoFrame.from_image(im)):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
    return root


@pytest.mark.parametrize(
    "version,video,metadata",
    [
        ("v3.0", False, True),
        ("v3.0", False, False),
        ("v2.1", False, True),
        ("v2.0", False, True),
        ("v3.0", True, True),
        ("v2.1", True, True),
    ],
)
def test_alignment(tmp_path, version, video, metadata):
    root = build_fixture(tmp_path, version, video, metadata)
    ds = load_dataset(
        root, recipe={"benchmark": "libero", "action_horizon": 3, "future_offset": 3}
    )
    assert len(ds) == 6
    for idx in [5, 0, 3, 2, 4]:
        ep, i = divmod(idx, 3)
        sample = ds[idx]
        assert sample["instruction"] == str(ep)
        assert sample["actions"][:, 0].tolist() == [ep * 10 + i + k for k in range(3)]
        for field, delta in [("rgb", 0), ("future_rgb", 3)]:
            assert abs(float(sample[field].mean()) - 20 * (6 * ep + i + delta)) <= 4
    assert not pickle.loads(pickle.dumps(ds)).tables
    assert len(load_dataset(root, recipe={"stage": "stage1"})) == 12
    assert (
        len(load_dataset(root, recipe={"benchmark": "libero", "action_horizon": 3}))
        == 8
    )
    with pytest.raises(IndexError):
        ds[6]


def test_dynamics_mask_and_selected_split(tmp_path):
    root = build_fixture(tmp_path)
    options = {
        "split": "test",
        "dynamics": True,
        "future_offset": 2,
        "state": {"representation": "absolute_eef", "rotation": "axis_angle"},
    }
    config = root / "source.yaml"
    config.write_text(yaml.safe_dump({"dataset": dict(options, root=".")}))
    cfg = dict(stage="stage2", model={"dynamics": {"max_horizon": 32}})
    ds = load_dataset(config=config, recipe=cfg)
    assert len(ds) == 4
    row = ds[0]
    assert row["robot_state_mask"].tolist() == [False] * 10 + [True] * 10
    np.testing.assert_allclose(
        row["future_robot_state"][10:], [0.2, 0, 0, 1, 0, 0, 0, 1, 0, 0.2], atol=1e-6
    )
    assert row["horizon"] == 2
    options["future_offset"] = 7
    config.write_text(yaml.safe_dump(options))
    with pytest.raises(ValueError, match="No full windows"):
        load_dataset(root, config=config, recipe=cfg)


def test_custom_policy_layout(tmp_path):
    root = build_fixture(tmp_path)
    config = root / "custom.yaml"
    options = yaml.safe_load(
        (
            Path(__file__).parents[1] / "configs/datasets/custom_single_arm.yaml"
        ).read_text()
    )
    options["dataset"].update(
        cameras={"head": "observation.images.head"}, action_horizon=3, future_offset=2
    )
    config.write_text(yaml.safe_dump(options))
    recipe = dict(
        benchmark="pretrain", action_horizon=32, future_offset=32, scene_weight=0.1
    )
    ds = load_dataset(root, config=config, recipe=recipe)
    ds.apply_recipe(recipe)
    row = ds[0]
    assert recipe["policy_layout"] == "robocasa"
    assert recipe["future_offset"] == 2 and recipe["action_horizon"] == 3
    assert len(recipe["policy_stats"]["normalizer_action.min.robocasa"]) == 26
    assert row["state"].shape == (10,) and row["actions"].shape == (3, 10)
    assert row["future_rgb"].mean() == 40


def test_relative_pose():
    state = np.array([1, 2, 3, 0, 0, np.pi / 2, 0.1])
    spec = dict(key="pose", rotation="axis_angle", representation="absolute_eef")
    _, cmd = policy_vectors(
        state, [state + [0.5, 0, 0, 0, 0, 0, 0]], spec, spec, "robotwin"
    )
    np.testing.assert_allclose(cmd[0], [0.5, 0, 0, 1, 0, 0, 0, 1, 0, 0.1], atol=1e-6)


def test_sampler_distributed():
    samplers = [BlockSampler(29, 7, i, 3, 123) for i in range(3)]
    values = [list(s) for s in samplers]
    assert all(len(a) == 10 for a in values) and len(set(sum(values, []))) == 29
    assert values[0] == list(samplers[0])
    samplers[0].set_epoch(1)
    assert values[0] != list(samplers[0])


def test_npz(tmp_path):
    np.savez(tmp_path / "one.npz", rgb=np.zeros((1, 8, 8, 3), dtype=np.uint8))
    assert load_dataset(tmp_path)[0]["rgb"].shape == (1, 8, 8, 3)


def test_camera_mapping_failures(tmp_path):
    root = build_fixture(tmp_path)
    cfg = root / "user.yaml"
    cfg.write_text("cameras: {head: misspelled}\n")
    with pytest.raises(KeyError, match="misspelled"):
        load_dataset(root, config=cfg)
    cfg.write_text(
        "cameras: {head: observation.images.head, right_wrist: observation.images.head}\n"
    )
    with pytest.raises(ValueError, match="distinct"):
        load_dataset(root, config=cfg)


def test_no_cross_episode_or_silent_video_fallback(tmp_path):
    root = build_fixture(tmp_path, video=True, metadata=False)
    with pytest.raises(ValueError, match="video time offsets"):
        load_dataset(root)


def test_stage2_rgb_only_and_stage1_config(tmp_path):
    project = Path(__file__).parents[1]
    cfg = yaml.safe_load((project / "configs/tokenizer/stage1.yaml").read_text())
    assert cfg["stage"] == "stage1"
    root = build_fixture(tmp_path)
    rgb = root / "rgb.yaml"
    rgb.write_text("future_offset: 2\ndynamics: false\n")
    ds = load_dataset(
        root,
        config=rgb,
        recipe=dict(stage="stage2", model={"dynamics": {"max_horizon": 32}}),
    )
    assert set(ds[0]) == {"rgb", "future_rgb", "cameras", "horizon"}
    assert len(ds) == 8


def test_custom_factory_still_overrides_auto_detection(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules, "my_data", SimpleNamespace(make=lambda root: [str(root)])
    )
    assert load_dataset(tmp_path, "my_data:make") == [str(tmp_path)]


def robotwin_fixture(root, version="v3.0", *, absolute=False, video=False):
    root = build_fixture(root, version, video=video)
    for path in (root / "data").rglob("*.parquet"):
        rows = pq.ParquetFile(path).read().to_pylist()
        for row in rows:
            t = row["frame_index"] + 10 * row["episode_index"]
            pose = [float(t), 1.0, 2.0, 0.0, 0.0, 0.0, 0.3]
            row["observation.state"] = pose * 2 if absolute else [float(t)] * 20
            row["action"] = pose * 2 if absolute else [float(t)] * 20
        save(path, rows)
    return root


@pytest.mark.parametrize(
    "version,video", [("v2.1", False), ("v3.0", False), ("v3.0", True)]
)
def test_robotwin_padding_stays_in_episode(tmp_path, version, video):
    root = robotwin_fixture(tmp_path, version, video=video)
    recipe = dict(benchmark="robotwin", action_horizon=3)
    ds = load_dataset(root, recipe=recipe)
    assert len(ds) == 12
    assert ds[3]["actions"][:, 0].tolist() == [3, 4, 5]
    assert ds[4]["actions"][:, 0].tolist() == [4, 5, 5]
    assert ds[5]["actions"][:, 0].tolist() == [5, 5, 5]
    assert ds[6]["actions"][:, 0].tolist() == [10, 11, 12]
    assert ds[11]["actions"][:, 0].tolist() == [15, 15, 15]
    assert ds[5]["instruction"] == "0" and ds[6]["instruction"] == "1"
    for path in ("configs/robotwin/action_only.yaml", "configs/robotwin/plato.yaml"):
        longer = load_dataset(root, recipe=yaml.safe_load(Path(path).read_text()))
        assert longer[5]["actions"].shape == (32, 20)
        assert np.all(longer[5]["actions"] == 5)
    cfg = root / "mapping.yaml"
    cfg.write_text("dataset: {right_padding: false}")
    strict = load_dataset(root, recipe=recipe, config=cfg)
    assert len(strict) == 8 and strict[4]["actions"][0, 0] == 10
    targets = load_dataset(root, recipe=dict(recipe, future_offset=2, scene_weight=0.1))
    assert len(targets) == 8
    assert abs(float(targets[3]["future_rgb"].mean()) - 100) <= 4
    # Custom dual-arm pretraining shares a layout but has its own window policy.
    cfg.write_text("dataset: {policy_layout: robotwin}")
    assert (
        len(load_dataset(root, recipe=dict(recipe, benchmark="pretrain"), config=cfg))
        == 8
    )


def test_robotwin_raw_pose_alignment_and_last_anchor(tmp_path):
    root = robotwin_fixture(tmp_path, absolute=True)
    cfg = root / "mapping.yaml"
    spec = dict(representation="absolute_eef", rotation="euler_xyz")
    opts = dict(
        action_offset=1, state=spec, action=spec, policy_normalization="estimate"
    )
    cfg.write_text(yaml.safe_dump(dict(dataset=opts)))
    recipe = dict(benchmark="robotwin", action_horizon=3)
    ds = load_dataset(root, config=cfg, recipe=recipe)
    assert len(ds) == 12
    assert ds[0]["actions"][:, 0].tolist() == [1, 2, 3]
    assert ds[3]["actions"][:, 0].tolist() == [1, 2, 2]
    assert ds[4]["actions"][:, 0].tolist() == [1, 1, 1]
    np.testing.assert_allclose(
        ds[5]["actions"], np.tile([-5, -1, -2] + [0] * 7, (3, 2))
    )
    np.testing.assert_allclose(
        ds[11]["actions"], np.tile([-15, -1, -2] + [0] * 7, (3, 2))
    )
    assert ds[6]["actions"][:, 0].tolist() == [1, 2, 3]
    ds.apply_recipe(recipe)
    assert recipe["policy_stats"]["normalizer_action.min.robotwin_agilex"][0] < -14
    cfg.write_text(yaml.safe_dump(dict(dataset=dict(opts, right_padding=False))))
    assert len(load_dataset(root, recipe=recipe, config=cfg)) == 6


def test_robotwin_rejects_invalid_window_mapping(tmp_path):
    root = robotwin_fixture(tmp_path)
    cfg = root / "mapping.yaml"
    for bad in (
        dict(action_offset=1),
        dict(action_offset=-1),
        dict(right_padding="false"),
    ):
        cfg.write_text(yaml.safe_dump(dict(dataset=bad)))
        with pytest.raises(ValueError, match="action_offset|right_padding"):
            load_dataset(
                root, recipe=dict(benchmark="robotwin", action_horizon=3), config=cfg
            )


@pytest.mark.parametrize("variant", ["action_only", "plato", "plato_context"])
def test_libero_benchmark_uses_next_action_and_explicit_override(tmp_path, variant):
    root = build_fixture(tmp_path)
    cfg = yaml.safe_load(Path(f"configs/libero/{variant}.yaml").read_text())
    cfg["action_horizon"] = 3
    ds = load_dataset(root, recipe=cfg)
    assert len(ds) == 6
    assert ds[0]["actions"][:, 0].tolist() == [1, 2, 3]
    assert ds[2]["actions"][:, 0].tolist() == [3, 4, 5]
    assert ds[3]["actions"][:, 0].tolist() == [11, 12, 13]
    assert ds[3]["state"][0] == 0 and ds[3]["instruction"] == "1"
    assert ds[0]["rgb"].mean() == 0
    mapping = root / "aligned.yaml"
    mapping.write_text("dataset: {action_offset: 0}")
    ds = load_dataset(root, config=mapping, recipe=cfg)
    ds.apply_recipe(cfg)
    assert cfg["action_offset"] == 0 and len(ds) == 8
    assert ds[0]["actions"][:, 0].tolist() == [0, 1, 2]


def test_offset_only_shifts_actions(tmp_path):
    root = build_fixture(tmp_path)
    mapping = root / "mapping.yaml"
    mapping.write_text("dataset: {action_offset: 1}")
    cfg = dict(benchmark="pi05", action_horizon=3, future_offset=2, scene_weight=0.01)
    ds = load_dataset(root, config=mapping, recipe=cfg)
    assert len(ds) == 6
    assert ds[2]["actions"][:, 0].tolist() == [3, 4, 5]
    assert ds[2]["rgb"].mean() == 40 and ds[2]["future_rgb"].mean() == 80
    from plato.policies.pi05.data import estimate_stats

    expected = np.quantile(
        [1, 2, 3, 2, 3, 4, 3, 4, 5, 11, 12, 13, 12, 13, 14, 13, 14, 15], 0.001
    )
    assert estimate_stats(ds)["actions"]["min"][0] == pytest.approx(expected)


def test_pi05_matched_windows_and_statistics(tmp_path):
    from plato.policies.pi05.data import estimate_stats, load_stats
    from plato.training.cli import training_batches

    root = build_fixture(tmp_path)
    reference = None
    for path in sorted(Path("configs/pi05").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        assert cfg["comparison_offset"] == cfg["action_horizon"] == 16
        cfg.update(
            action_horizon=3,
            comparison_offset=3,
            future_offset=3 if cfg["scene_weight"] else 0,
        )
        ds = load_dataset(root, recipe=cfg)
        assert len(ds) == 6
        assert ("future_rgb" in ds[0]) == bool(cfg["scene_weight"])
        assert len(training_batches(ds, cfg, 0, 1, 4, 0)) == 1
        samples = ([r["actions"].tolist() for r in ds], estimate_stats(ds))
        if reference is None:
            reference = samples
        assert samples == reference
    fixed = {k: dict(q001=[-2] * 7, delta_001=[4] * 7) for k in ("state", "actions")}
    (root / "meta/norm_stats.json").write_text(json.dumps(fixed))
    assert load_stats(ds, root)["actions"]["min"] == [-2] * 7
