"""Small CPU checks for full-policy training contracts."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from plato.integration.attention_mask import branch_masks
from plato.integration.supervision import prefix_mask
from plato.policies.pi05.data import Pi05Inputs, load_stats
from plato.policies.pi05.weights import canonical, weight_files
from plato.training.cli import prepare_host
from plato.training.kernels import prefix_bounds
from plato.training.schedule import learning_rate


def test_flash_bounds_ignore_missing_views_and_text_padding():
    valid = torch.tensor(
        [[True, False, True, True, False], [True, True, False, False, False]]
    )
    visible = prefix_mask(valid, 4)
    bounds = prefix_bounds(visible)
    assert bounds.dtype == torch.int32
    low, high = bounds[:, 0].unbind(-1)
    query = torch.arange(visible.size(1))[None, :, None]
    restored = (query < low[:, None, :]) & (query >= high[:, None, :])
    active = visible.any(-1)
    assert torch.equal(visible[active], restored[active])


def test_wall_action_branch_contains_newline_but_does_not_train_on_it():
    ids = torch.tensor(
        [[4, 1, 9, 2, 11, 3, 7, 5, 8, 8, 0], [4, 1, 9, 9, 2, 11, 3, 7, 5, 8, 8]]
    )
    labels, masks = branch_masks(ids, 1, 2, 3, 5, 8, 2)
    assert masks["action_branch_positions"][ids == 11].all()
    assert labels[ids == 11].eq(-100).all()
    assert labels[ids == 2].eq(2).all()
    assert masks["scene_loss_positions"].sum().item() == 4
    assert not masks["action_branch_positions"][ids == 3].any()


def test_step_schedules_match_training_phases():
    for stage in ("stage1", "stage2"):
        cfg = yaml.safe_load(Path(f"configs/tokenizer/{stage}.yaml").read_text())
        assert learning_rate(cfg, None, 1e-4, 0) == 0
        assert learning_rate(cfg, None, 1e-4, 500) == pytest.approx(5e-5)
        assert learning_rate(cfg, None, 1e-4, 1000) == 1e-4
        assert learning_rate(cfg, None, 1e-4, 100000) == cfg["min_lr"]
    for group, peak, start in [
        ("student_encoder", 1e-6, 1000),
        ("dynamics_heads", 1e-4, 2000),
    ]:
        assert learning_rate(cfg, group, peak, start - 1) == 0
        assert learning_rate(cfg, group, peak, start) == peak
    cfg = yaml.safe_load(
        Path("configs/pi05/continuous_context_supervision.yaml").read_text()
    )
    assert learning_rate(cfg, None, 1.0, 0) == 1 / 1001
    assert learning_rate(cfg, None, 1.0, 1000) == 1.0
    assert learning_rate(cfg, None, 1.0, 30000) == 0.1


def test_legacy_host_keeps_per_window_contract():
    h = SimpleNamespace(
        prepare_window=lambda row, device: dict(images=[torch.tensor([[row["index"]]])])
    )
    rows = [dict(index=1), dict(index=2)]
    assert prepare_host(h, rows, "cpu")["images"][0].tolist() == [[1], [2]]
    h.prepare_batch = lambda rows, device: len(rows)
    assert prepare_host(h, rows, "cpu") == 2


def test_checkpoint_shards_and_openpi_aliases(tmp_path):
    p = "paligemma_with_expert.paligemma."
    assert canonical("module." + p + "vision_tower.a") == p + "model.vision_tower.a"
    assert (
        canonical(p + "language_model.model.layers.0")
        == p + "model.language_model.layers.0"
    )
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps(dict(weight_map={"a": "b.safetensors", "b": "a.safetensors"}))
    )
    assert [p.name for p in weight_files(tmp_path)] == [
        "a.safetensors",
        "b.safetensors",
    ]
    index.write_text(json.dumps(dict(weight_map={"a": "../other.safetensors"})))
    with pytest.raises(ValueError):
        weight_files(tmp_path)


def test_external_normalization_and_unpadding(tmp_path):
    f = tmp_path / "norm_stats.json"
    f.write_text(
        json.dumps(
            {
                "norm_stats": {
                    k: dict(q01=[1, 2], q99=[5, 6]) for k in ("state", "actions")
                }
            }
        )
    )
    rows = [dict(state=[1, 2], actions=np.ones((16, 2)))]
    obj = object.__new__(Pi05Inputs)
    obj.stats = load_stats(rows, tmp_path, f)
    obj.action_dim = 2
    x = np.array([[2.0, 5.0]], dtype=np.float32)
    vals = obj.normalize("actions", x)
    np.testing.assert_allclose(vals, [[-0.5, 0.5]])
    out = obj.decode_actions(torch.nn.functional.pad(torch.from_numpy(vals), (0, 30)))
    np.testing.assert_allclose(out.numpy(), x)
    with pytest.raises(ValueError):
        obj.normalize("state", np.array([[np.nan, 2.0]]))


@pytest.mark.parametrize("file", sorted(Path("configs/pi05").glob("*.yaml")))
def test_pi05_leaves_future_out_of_inference(file):
    cfg = yaml.safe_load(file.read_text())
    assert cfg["future_offset"] == (16 if cfg["scene_weight"] else 0)
    p = object.__new__(Pi05Inputs)
    p.cfg = cfg
    p.device = "cpu"
    p.roles = ["head", "right_wrist"]
    p.action_dim = 2
    p.horizon = cfg["action_horizon"]
    p.stats = {k: dict(min=[-1, -1], delta=[2, 2]) for k in ("state", "actions")}
    p.prompt = lambda rows, state, branch: (
        torch.ones(len(rows), 3, dtype=torch.long),
        torch.ones(len(rows), 3, dtype=torch.bool),
    )
    from plato.data.vision import RGBTransform

    p.augment = RGBTransform()
    p.scene = lambda views, continuous=False: torch.full(
        (len(views), 128, 16) if continuous else (len(views), 128),
        float(np.asarray(views[0]["head"]).mean()),
    )
    images = np.zeros((2, 32, 32, 3), dtype="uint8")
    rows = [
        dict(rgb=images, cameras=p.roles, state=[0, 1], instruction="pick")
        for _ in range(2)
    ]
    batch = p.prepare(rows, False)
    assert "scene_inputs" not in batch and "actions" not in batch
    assert batch["observation"].image_masks["right_wrist_0_rgb"].all()
    assert not batch["observation"].image_masks["left_wrist_0_rgb"].any()
    assert batch["action_dof_mask"].sum() == 2 * 16 * 2
    for row in rows:
        row.update(actions=np.ones((16, 2)), future_rgb=images + 10, horizon=16)
    cfg["augment"] = False
    train = p.prepare(rows)
    if cfg["context"]:
        assert torch.equal(train["scene_context"], batch["scene_context"])
        assert not train["scene_context"].any()
    if cfg["scene_weight"]:
        assert train["scene_inputs"]["target_ids"].eq(10).all()
    else:
        assert "scene_inputs" not in train


def test_pi05_supported_recipe_matrix_and_checkpoint_guard(tmp_path):
    from plato import Pi05Policy
    from plato.policies.pi05.adapter import Pi05PLATO
    from plato.policies.pi05.pi0_config import PI0Config

    assert PI0Config().use_fused_projections
    variants = {
        p.stem: yaml.safe_load(p.read_text())
        for p in Path("configs/pi05").glob("*.yaml")
    }
    assert set(variants) == {
        "baseline",
        "supervision",
        "continuous_context",
        "continuous_context_supervision",
    }
    assert {(v["context"], v["scene_weight"]) for v in variants.values()} == {
        (c, w) for c in (None, "continuous") for w in (0.0, 0.01)
    }
    (tmp_path / "pi05.json").write_text(json.dumps({"context": "discrete"}))
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        Pi05Policy.from_pretrained(tmp_path, device="cpu")
    with pytest.raises(ValueError, match="continuous"):
        Pi05PLATO(
            torch.nn.Identity(), torch.nn.Identity(), width=16, context="discrete"
        )
