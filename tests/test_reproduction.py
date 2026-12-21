"""Regression checks for experiment identity and the training data stream."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
import yaml

import plato
from plato.data.temporal_sampler import GlobalSampler
from plato.evaluation import robocasa, runner
from plato.evaluation.results import evaluation_run
from plato.training.cli import (
    apply_training_defaults,
    batches,
    export,
    loader_options,
    pi05_output_path,
    reserve_pi05_output,
    training_batches,
)


def fake_policy(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "processor").mkdir(exist_ok=True)
    for name in (
        "policy_config.json",
        "config.json",
        "normalization.json",
        "processor/tokenizer.json",
    ):
        (path / name).write_text("{}")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"param": "model.safetensors"}})
    )
    (path / "model.safetensors").write_bytes(b"weights")
    return NS(
        path=path, info={"name": "policy", "benchmark": "robocasa", "step": 20000}
    )


def test_separate_checkpoints_and_resume(tmp_path, monkeypatch, capsys):
    a, b = [fake_policy(tmp_path / name / "step_00020000") for name in ("a", "b")]
    (b.path / "model.safetensors").write_bytes(b"different")
    calls = []

    class Evaluator:
        def __init__(self, policy, seed):
            self.policy = policy

        def run_episode(self, *args, **kwargs):
            calls.append(self.policy.path)
            return {"success": True}

    monkeypatch.setattr(robocasa, "RoboCasaEvaluator", Evaluator)
    root = tmp_path / "results"

    def run(p):
        monkeypatch.setitem(
            plato.__dict__, "PLATOPolicy", NS(from_pretrained=lambda *a, **k: p)
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "eval",
                "--checkpoint",
                str(p.path),
                "--task",
                "PnPCounterToCab",
                "--episodes",
                "1",
                "--output",
                str(root),
            ],
        )
        runner.main("robocasa")

    run(a)
    run(b)
    run(a)
    assert calls == [a.path, b.path]
    assert len(list(root.rglob("run.json"))) == 2
    summarize = runpy.run_path("scripts/summarize_results.py")["summarize"]
    summarize(root)
    assert capsys.readouterr().out.count("overall 1/1") == 2
    for result in root.rglob("*.jsonl"):
        row = json.loads(result.read_text())
        row["run_id"] = "wrong"
        result.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Incompatible"):
        run(b)


def test_run_tracks_inputs_and_manifest(tmp_path):
    p = fake_policy(tmp_path / "policy")
    p.info["context"] = "pre_vq"
    encoder = tmp_path / "encoder"
    encoder.write_bytes(b"abc")
    p.tokenizer = NS(encoding_files={"encoder": encoder})
    args = NS(output=tmp_path / "results", seed=0, episodes=1)

    def run():
        return evaluation_run(p, "libero", args, tmp_path)

    first = run()
    args.shard = 1
    assert run() == first
    encoder.write_bytes(b"xyz")
    second = run()
    assert first != second
    (p.path / "processor/tokenizer.json").write_text('{"new":1}')
    third = run()
    assert third != second
    args.episodes = 2
    output, key = run()
    assert key != third[1]
    (output / "run.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest mismatch"):
        run()


@pytest.mark.parametrize("epoch", [0, 3])
def test_wallx_global_sampler(epoch):
    rng = np.random.RandomState(10237 + epoch)
    indices = np.arange(101)
    rng.shuffle(indices)
    indices = np.r_[indices, indices[:3]]
    state = rng.get_state()
    for rank in range(8):
        expected = indices[rank::8].copy()
        rng.set_state(state)
        rng.shuffle(expected)
        sampler = GlobalSampler(101, rank, 8, 10237)
        sampler.set_epoch(epoch)
        assert list(sampler) == expected.tolist()
    assert list(GlobalSampler(1, 7, 8, 42)) == [0]


@pytest.mark.parametrize("block", [0, 8])
def test_resume_consumed_batches(block):
    dataset = range(46)
    options = (dataset, {"seed": 7}, 0, 2, 4)
    cursor = training_batches(*options, block)
    stream = batches(*options, cursor=cursor)
    for _ in range(5):
        next(stream)
    saved = cursor.state_dict()
    expected = [next(stream) for _ in range(4)]
    restored = training_batches(*options, block)
    restored.load_state_dict(saved)
    replay = batches(*options, cursor=restored)
    assert [next(replay) for _ in range(4)] == expected
    cursor = training_batches(*options, block)
    planned = list(cursor)
    cursor.advance(2)
    cursor.advance(0)
    restored.load_state_dict(cursor.state_dict())
    assert list(restored) == [planned[1], *planned[3:]]
    cursor.advance(1)
    assert cursor.next_batch == 3
    with pytest.raises(ValueError, match="Resume"):
        training_batches(dataset, {"seed": 7}, 1, 2, 4, block).load_state_dict(saved)


@pytest.mark.parametrize(
    "world,bs,acc", [(1, 1, 128), (2, 16, 4), (4, 16, 2), (8, 16, 1)]
)
def test_pi05_defaults_and_overrides(world, bs, acc):
    for path in Path("configs/pi05").glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        args = NS(
            host=None,
            optimizer=None,
            batch_size=None,
            accumulation=None,
            save_every=None,
            dmuon_backend=None,
            workers=None,
            shuffle_block=None,
            in_order=None,
            prefetch_factor=None,
        )
        apply_training_defaults(args, cfg, world)
        assert (args.batch_size, args.accumulation) == (bs, acc)
        assert args.optimizer == ("dmuon" if world > 1 else "adamw")
        assert args.dmuon_backend == "pure" and cfg["attention"] == "sdpa"
        assert (
            args.save_every == 5000
            and cfg["max_steps"] == cfg["schedule_steps"] == 30000
        )
        assert loader_options(args, cfg, True) == {
            "workers": 8,
            "prefetch_factor": 4,
            "in_order": False,
            "shuffle_block": 0,
        }
        args.batch_size, args.accumulation, args.dmuon_backend = 3, 1, "fsdp2"
        args.workers, args.in_order = 0, True
        apply_training_defaults(args, cfg, world)
        assert (args.batch_size, args.accumulation, args.dmuon_backend) == (
            3,
            1,
            "fsdp2",
        )
        assert loader_options(args, cfg, True)["workers"] == 0
        assert loader_options(args, cfg, True)["in_order"]


def test_auto_launcher(monkeypatch):
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(sys, "argv", ["scripts/train_pi05.py", "--data-root", "sample"])

    def capture(executable, argv):
        assert "--nproc-per-node=8" in argv
        assert argv[-3:] == sys.argv
        raise SystemExit(0)

    monkeypatch.setattr("os.execv", capture)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path("scripts/train_pi05.py")["main"]()
    assert exc.value.code == 0


def test_pi05_output_paths(tmp_path):
    paths = set()
    for path in Path("configs/pi05").glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        args = NS(config=path, output=None, resume=None)
        output = pi05_output_path(args, cfg)
        assert output == Path("outputs/pi05") / cfg["variant"]
        paths.add(output)
        args.resume = tmp_path / "previous/resume.pt"
        assert pi05_output_path(args, cfg) == args.resume.parent
        args.output = tmp_path / "custom"
        assert pi05_output_path(args, cfg) == args.output
    assert len(paths) == 4


def test_pi05_output_protection(tmp_path):
    run = tmp_path / "run"
    recovery = run / "resume.pt"
    step = run / "step_00005000"
    with reserve_pi05_output(run, None):
        with pytest.raises(RuntimeError, match="Another pi0.5 job"):
            with reserve_pi05_output(run, None):
                pytest.fail("Concurrent writer acquired the same output")
        step.mkdir()
        (step / "model.safetensors").write_bytes(b"original weights")
    with pytest.raises(FileExistsError, match="Checkpoints already exist"):
        with reserve_pi05_output(run, None):
            pytest.fail("A weights-only run was accepted for overwrite")
    recovery.write_bytes(b"original state")
    for resume in (None, tmp_path / "other/resume.pt"):
        with pytest.raises(FileExistsError, match="Checkpoints already exist"):
            with reserve_pi05_output(run, resume):
                pytest.fail("Unexpected reuse of a previous run")
    with reserve_pi05_output(run, recovery):
        with pytest.raises(FileExistsError):
            export(None, {"benchmark": "pi05"}, step, {}, 5000)
    assert recovery.read_bytes() == b"original state"
    assert (step / "model.safetensors").read_bytes() == b"original weights"
