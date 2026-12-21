"""Regression checks for the Wall-OSS training inputs and checkpoint conventions."""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
import yaml
from scipy.fft import dct

from plato.integration.context import ContinuousContext
from plato.policies.walloss.policy import prompt
from plato.training.policy_trainer import PolicyTrainer, configure_policy


@pytest.mark.parametrize(
    "layout,offset,width",
    [("robotwin", 0, 20), ("robocasa", 10, 10), ("libero", 0, 7), ("pretrain", 0, 26)],
)
def test_fast_encodes_only_active_columns(layout, offset, width):
    # Stop at the actual call to FAST BPE so no policy weights are needed.
    class Captured(Exception):
        pass

    received = []

    def capture(texts):
        received.extend(texts)
        raise Captured

    identity = NS(normalize_data=lambda data, keys: data)
    trainer = NS(
        cfg=dict(action_horizon=4, flow_samples=2, future_offset=0),
        policy=NS(device="cpu", info=dict(normalization_key="test")),
        layout=layout,
        action_stats=identity,
        state_stats=identity,
        fast=NS(encode_batch=capture),
        fast_config=dict(scale=10, min_token=-354),
    )
    rng = np.random.default_rng(21)
    a = rng.uniform(-1, 1, (4, width)).astype("f")
    padded = rng.uniform(-1, 1, (4, 26)).astype("f")
    mask = np.zeros(26, dtype=bool)
    mask[offset : offset + width : 2] = True
    rows = [
        dict(state=np.zeros(width), actions=a),
        dict(state=np.zeros(26), actions=padded, mask=mask),
    ]
    with pytest.raises(Captured):
        PolicyTrainer.prepare(trainer, rows)
    assert len(received) == 2
    for text, chunk in zip(received, (a, padded[:, mask])):
        expected = np.round(dct(chunk, axis=0, norm="ortho") * 10).astype(int) + 354
        np.testing.assert_array_equal(list(map(ord, text)), expected.reshape(-1))
    with pytest.raises(ValueError, match="active action dimension"):
        PolicyTrainer.prepare(trainer, [dict(rows[1], mask=np.zeros(26))])


def test_libero_context_prompt_matches_training_and_keeps_deployed_template():
    info = dict(
        benchmark="libero",
        cameras=["head", "right_wrist"],
        context="pre_vq",
        task={"use_state_string_representation": False},
    )
    args = ("pick up the bowl", torch.zeros(26), torch.ones(26))
    train = prompt(info, *args, train=True)
    infer = prompt(info, *args)
    assert "\nTask: pick up the bowl\n" in train
    assert train.count("<|scene|>") == 128
    assert infer == train.replace("\nTask: ", "\nInstruction: ")
    info["context"] = None
    assert prompt(info, *args, train=True) == prompt(info, *args)


def test_walloss_projector_matches_reference_seed():
    folder = Path(__file__).parents[1] / "configs/libero"
    cfg = yaml.safe_load((folder / "plato_context.yaml").read_text())
    model = NS(
        config=NS(update_model_config=lambda task: None), set_normalizer=lambda *a: None
    )
    policy = NS(
        model=model,
        info=dict(benchmark="pretrain", name=cfg["pretrained"]),
        processor=NS(tokenizer=range(266519)),
        device="cpu",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(777)
        configure_policy(policy, cfg, folder)
        proj = model.scene_register_projector
        torch.random.default_generator.manual_seed(10240)
        ref = torch.empty((2048, 16))
        torch.nn.init.xavier_uniform_(ref)
        assert torch.equal(proj.proj.weight, ref)
        assert torch.count_nonzero(proj.proj.bias) == 0
        assert torch.equal(proj.norm.weight, torch.ones(16))
        assert torch.count_nonzero(proj.norm.bias) == 0
        # Changing the local seed preserves the caller's RNG sequence.
        before = torch.random.get_rng_state()
        alt = ContinuousContext(2048, init_seed=1)
        after = torch.random.get_rng_state()
        torch.random.set_rng_state(before)
        same = ContinuousContext(2048, init_seed=10240)
        assert torch.equal(torch.random.get_rng_state(), after)
        assert torch.equal(same.proj.weight, ref)
        assert not torch.equal(alt.proj.weight, ref)


def test_dynamic_flow_count():
    from plato.training.flow import flow_count

    for name, limit in (("action_only", 781), ("plato_supervision", 911)):
        cfg = yaml.safe_load(Path(f"configs/pretrain/{name}.yaml").read_text())
        assert cfg["drop_seq_length"] == limit
        assert cfg["adaptive_num_flow_samples"] == dict(enabled=True, min=2, max=10)
        assert cfg["flow_samples"] == 8
        count, keep = flow_count(
            torch.tensor([100, limit - 96, limit - 31]), 32, limit, 2, 10
        )
        assert count == 4 and keep.tolist() == [True, True, False]
        assert flow_count(torch.tensor([100]), 32, limit, 2, 10)[0] == 10
        with pytest.raises(ValueError, match="No samples"):
            flow_count(torch.tensor([limit - 31]), 32, limit, 2, 10)


def test_flow_expansion_removes_matching_packed_views_and_pads_right():
    from plato.training.flow import expand_flow

    ids = torch.tensor(
        [[1, 2, 9, 9, 0, 0, 0, 0], [1, 2, 3, 4, 5, 6, 9, 9], [1, 2, 3, 9, 9, 0, 0, 0]]
    )
    data = {
        "input_ids": ids,
        "attention_mask": ids.ne(0).long(),
        "pixel_values": torch.arange(12)[:, None],
        "image_grid_thw": torch.tensor([[1, 1, n] for n in [1, 1, 2, 3, 1, 4]]),
    }
    k, rows = expand_flow(
        data, horizon=2, budget=9, minimum=2, maximum=10, action_id=9, pad_id=0, views=2
    )
    assert k == 3 and rows.tolist() == [0, 2]
    assert data["input_ids"].tolist() == [
        [1, 2, 9, 9, 9, 9, 9, 9, 0],
        [1, 2, 3, 9, 9, 9, 9, 9, 9],
    ]
    assert torch.equal(data["attention_mask"].bool(), data["input_ids"] != 0)
    assert data["pixel_values"][:, 0].tolist() == [0, 1, 7, 8, 9, 10, 11]
    assert data["image_grid_thw"][:, -1].tolist() == [1, 1, 1, 4]


def test_scene_rows_are_reset_even_when_the_vocab_is_already_full():
    from plato.training.initialization import (
        initialize_scene_rows,
        scene_vocabulary,
        _token_hash_normal_rows,
    )

    weight = torch.arange(266519 * 2, dtype=torch.float32).view(-1, 2) / 1e6
    before = weight.clone()

    class Tokens:
        def __len__(self):
            return 266519

        def convert_tokens_to_ids(self, names):
            assert names == scene_vocabulary()
            return list(range(248084, 264471))

    model = NS(
        get_input_embeddings=lambda: NS(weight=weight),
        config=NS(text_config=NS(initializer_range=0.02)),
        tie_weights=lambda: None,
    )
    initialize_scene_rows(model, Tokens(), 10242)
    assert torch.equal(weight[:248084], before[:248084])
    assert torch.equal(weight[264471:], before[264471:])
    expected = _token_hash_normal_rows(
        scene_vocabulary(), 2, mean=before[:248320].mean(0), std=0.02, seed=10242
    )
    torch.testing.assert_close(weight[248084:264471], expected)
