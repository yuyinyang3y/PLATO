import csv
from pathlib import Path
import torch
import pytest
import numpy as np

from plato.integration.attention_mask import branch_masks
from plato.integration.supervision import prefix_mask, SceneSupervision
from plato.policies.walloss.core.ops.attention_mask import _isolated_branch_visibility
from plato.tokenizer.processing import preprocess_vggt_images
from plato.tokenizer.quantizer import FunctionalLearnedVQAutoencoder
from plato.evaluation.robotwin import RobotwinEnv
from plato.evaluation.robocasa import master_delta_to_osc
from plato.policies.pi05.adapter import Pi05PLATO
from plato.data.dataset import cameras


def test_isolation():
    ids = torch.tensor([[31, 32, 1, 5, 2, 3, 6, 7, 4, 8, 8, 8, 8]])
    labels, masks = branch_masks(ids, 1, 2, 3, 4, 8, 2)
    assert labels.tolist() == [
        [-100, -100, -100, 5, 2, -100, 6, 7, 4, -100, -100, -100, -100]
    ]
    vis = _isolated_branch_visibility(ids == 8, masks)[0]
    assert not vis[2:5, 5:9].any() and not vis[5:9, 2:5].any()
    assert not vis[9:, 2:9].any() and not vis[9:11, 11:].any()
    assert vis[9:11, 9:11].all() and vis[:, 0].all()
    values = torch.rand(1, 13, 16)
    changed = values.clone()
    changed[:, 5:9] += 10

    def apply(v):
        return torch.nn.functional.scaled_dot_product_attention(v, v, v, attn_mask=vis)

    torch.testing.assert_close(apply(values)[:, 9:], apply(changed)[:, 9:])


def test_prefix_loss():
    net = SceneSupervision(32, 16)
    valid = torch.tensor([[True, True, False]])
    mask = prefix_mask(valid, 4)
    assert not mask[:, :3, 3:].any() and mask[0, 0, 1] and not mask[0, :, 2].any()

    def forward(x, m, p):
        assert m.shape[-1] == x.shape[1]
        return torch.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=m)

    loss = net.loss(forward, torch.randn(1, 3, 32), valid, torch.tensor([[1, 7]]))
    loss.backward()
    assert loss.isfinite() and net.lm_head.weight.grad.norm() > 0


def test_quantizer_roundtrip():
    q = FunctionalLearnedVQAutoencoder(
        latent_dim=32,
        num_scene_queries=8,
        num_heads=4,
        codebook_dim=4,
        codebook_size=16,
        pre_layers=1,
        post_layers=1,
        decoder_width=32,
        decoder_heads=4,
        decoder_layers=1,
        decoder_style="titok_query",
        kmeans_init=False,
    ).eval()
    z = q(torch.randn(2, 8, 32))
    assert z["indices"].shape == (2, 8, 1)
    torch.testing.assert_close(
        q.decode_indices(z["indices"])["recovered_final"], z["recovered_final"]
    )
    with pytest.raises(ValueError):
        q.decode_indices(torch.full((1, 8), 16))


def test_preprocess():
    obs = cameras(dict(rgb=np.zeros((2, 256, 256, 3), np.uint8)))
    assert list(obs) == ["head", "right_wrist"]
    assert preprocess_vggt_images(obs.values(), 256).shape == (2, 3, 256, 256)


def test_action_semantics():
    identity = [1, 0, 0, 0, 1, 0]
    delta = np.array([[0.0, 0.0, 0.0, *identity, 0.1]], np.float32)
    osc = master_delta_to_osc(delta, env_action_dim=12)
    assert osc.shape == (1, 12) and osc[0, -1] == -1
    obj = RobotwinEnv.__new__(RobotwinEnv)
    obj._state_data = np.tile([1.0, 2.0, 3.0, *identity, 0.0], 2)
    cmd = obj._absolute_commands(np.tile(delta, (1, 2)))
    np.testing.assert_allclose(cmd[0, :7], [1, 2, 3, 1, 0, 0, 0], atol=1e-6)


@pytest.mark.parametrize(
    "suite,variant,success,total",
    [
        ("robotwin", "action_only", 8939, 10000),
        ("robotwin", "plato", 9002, 10000),
        ("robocasa", "action_only", 584, 1200),
        ("robocasa", "plato", 660, 1200),
        ("libero_plus", "action_only", 8149, 10030),
        ("libero_plus", "plato", 8909, 10030),
        ("libero_plus", "plato_context", 9015, 10030),
    ],
)
def test_results(suite, variant, success, total):
    p = Path(__file__).parents[1] / "results" / suite / (variant + ".csv")
    with p.open() as f:
        rows = list(csv.DictReader(f))
    assert sum(int(r["successes"]) for r in rows) == success
    assert sum(int(r["trials"]) for r in rows) == total


def test_pi05_future_is_not_in_action_prefix():
    from types import SimpleNamespace

    class Tokenizer(torch.nn.Module):
        def encode(self, images):
            return (
                SimpleNamespace(pre_vq=images)
                if images.ndim == 3
                else SimpleNamespace(ids=images)
            )

    class Host(torch.nn.Module):
        def embed_observation(self, batch):
            assert "future_images" not in batch
            return batch["prefix"], torch.ones(1, 3, dtype=torch.bool)

        def flow_loss(self, obs, prefix, valid):
            assert "future_images" not in obs
            return prefix.square().mean()

        def run_prefix_lm(self, x, mask, positions):
            return torch.nn.functional.scaled_dot_product_attention(
                x, x, x, attn_mask=mask
            )

        def sample_actions(self, obs, prefix, valid):
            return prefix

    adapter = Pi05PLATO(Host(), Tokenizer(), width=16)
    obs = {"prefix": torch.randn(1, 3, 16), "images": torch.randn(1, 8, 16)}
    result = adapter.predict_action(obs)
    adapter(dict(obs, future_images=torch.randint(100, (1, 8)))).backward()
    assert result.shape == (1, 11, 16) and adapter.scene.lm_head.weight.grad is not None
    assert adapter.scene.projector.proj.weight.grad is not None
    torch.testing.assert_close(result, adapter.predict_action(obs))


def test_initialization_covers_released_vocab():
    from plato.training.initialization import _token_hash_normal_rows

    kwargs = dict(seed=10242, mean=torch.zeros(8), std=0.02)
    whole = _token_hash_normal_rows(["a", "b"], 8, **kwargs)
    assert torch.equal(whole[1:], _token_hash_normal_rows(["b"], 8, **kwargs))


def test_paligemma_host_interface():
    from types import SimpleNamespace
    from plato.policies.pi05.paligemma import PaliGemmaHost

    class Backbone(torch.nn.Module):
        def forward(self, inputs_embeds, attention_mask, **kwargs):
            assert attention_mask.shape[-1] == attention_mask.shape[-2]
            return inputs_embeds, None

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(action_horizon=4, action_dim=8)
            self.paligemma_with_expert = Backbone()
            self.action_out_proj = torch.nn.Linear(8, 8)

        def _prepare_attention_masks_4d(self, m):
            return m[:, None]

        def embed_suffix(self, state, noisy, time):
            pad = torch.ones_like(noisy[:, :, 0], dtype=torch.bool)
            return noisy, pad, ~pad, None

        def sample_time(self, batch, device):
            return torch.rand(batch, device=device)

    net = PaliGemmaHost(Policy(), lambda row, device: row, steps=2)
    x = torch.rand(2, 8, 8)
    valid = torch.ones(2, 8, dtype=torch.bool)
    batch = {"actions": torch.rand(2, 4, 8), "state": torch.zeros(2, 8)}
    net.flow_loss(batch, x, valid).backward()
    assert net.sample_actions(batch, x, valid).shape == (2, 4, 8)


def test_window_layout_and_mask_errors():
    with pytest.raises(ValueError):
        cameras({"rgb": np.zeros((2, 16, 16, 3)), "cameras": ["head", "head"]})
    with pytest.raises(ValueError):
        branch_masks(torch.tensor([[1, 1, 2]]), 1, 2, None, None, 3, 2)
