"""End-to-end pi0.5 training, checkpoint export and inference."""

import json
import shutil
import torch
from safetensors.torch import save_file
from huggingface_hub import split_torch_state_dict_into_shards

from .weights import ALIAS, create_model, locate
from .pi0_config import PI0Config
from .data import Pi05Inputs, sentencepiece_path, load_stats
from ...data.dataset import cameras
from ...tokenizer.modeling import PLATOTokenizer, ROLES


def model_config(cfg, stats):
    return PI0Config(
        pi05=True,
        dtype="bfloat16",
        action_horizon=cfg["action_horizon"],
        action_dim=len(stats["actions"]["min"]),
        max_state_dim=32,
        max_action_dim=32,
        max_token_len=cfg.get("max_token_len", 200),
        use_state_string_representation=True,
        use_fused_projections=True,
        use_batched_vision_encoder=True,
        mask_padded_action_loss=True,
        zero_padded_noise=True,
        include_padded_action_in_loss=False,
        attn_implementation=cfg.get("attention", "sdpa"),
        rope_backend="xcompute" if cfg.get("xcompute") else "native",
        use_xcompute_adarms=cfg.get("xcompute", False),
        use_fused_geglu=cfg.get("xcompute", False),
        scene_token_config={
            "context": cfg["context"],
            "logit_chunk_size": cfg.get("logit_chunk_size", 128),
        },
        scene_init_seed=cfg.get("scene_init_seed", 10240),
        scene_loss_weight=cfg["scene_weight"],
    )


def build_native(args, cfg, device, dataset):
    path = locate(args.pretrained)
    folder = path.parent if path.is_file() else path
    text = sentencepiece_path(folder, args.text_tokenizer)
    roles = list(cameras(dataset[0]))
    cfg["roles"] = [k for k in ROLES if k in roles]
    if not cfg["roles"] or len(roles) != len(cfg["roles"]):
        raise ValueError(f"Unknown camera layout {roles}")
    stats = load_stats(dataset, folder, args.norm_stats)
    tok = None
    if cfg["context"] or cfg["scene_weight"]:
        if not args.tokenizer:
            raise ValueError("Use --tokenizer for PLATO conditioning or supervision")
        tok = PLATOTokenizer.from_pretrained(
            args.tokenizer, decoder=False, device=device
        )
    model = create_model(path, model_config(cfg, stats)).to(device)
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(num_layers=18, ckpt_vision_tower=True)
    model.inputs = Pi05Inputs(cfg, stats, text, tok, device)
    return model


def export_native(model, cfg, dest, weights, step):
    # Joint layer wrappers register references to existing Gemma layers.
    # Save only canonical names, once per storage.
    state = {k: v for k, v in weights.items() if not k.startswith(ALIAS)}
    for k, v in weights.items():
        if k.startswith(ALIAS):
            idx, kind, tail = k[len(ALIAS) :].split(".", 2)
            branch = {
                "vlm_layer": "paligemma.model.language_model",
                "expert_layer": "gemma_expert.model",
            }[kind]
            state.setdefault(f"paligemma_with_expert.{branch}.layers.{idx}.{tail}", v)
    split = split_torch_state_dict_into_shards(state, max_shard_size="4GB")
    for name, keys in split.filename_to_tensors.items():
        save_file({k: state[k].detach().contiguous() for k in keys}, dest / name)
    index = dict(metadata=split.metadata, weight_map=split.tensor_to_filename)
    (dest / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (dest / "pi05.json").write_text(json.dumps(dict(cfg, step=step), indent=2))
    (dest / "normalization.json").write_text(json.dumps(model.inputs.stats, indent=2))
    shutil.copyfile(model.inputs.text_path, dest / "paligemma_tokenizer.model")


class Pi05Policy:
    @classmethod
    def from_pretrained(
        cls,
        source,
        *,
        device="cuda",
        tokenizer=None,
        vggt_path=None,
        text_tokenizer=None,
    ):
        path = locate(source)
        root = path if path.is_dir() else path.parent
        cfg = json.loads((root / "pi05.json").read_text())
        if cfg.get("context") not in (None, "continuous"):
            raise ValueError(
                "Incompatible checkpoint. This policy requires continuous or no context."
            )
        cfg.update(attention="sdpa", xcompute=False)
        stats = json.loads((root / "normalization.json").read_text())
        teacher = None
        if cfg["context"]:
            if not tokenizer:
                raise ValueError("Context inference requires --tokenizer")
            teacher = PLATOTokenizer.from_pretrained(
                tokenizer, device=device, decoder=False, vggt_path=vggt_path
            )
        obj = cls()
        obj.model = (
            create_model(path, model_config(cfg, stats))
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        obj.inputs = Pi05Inputs(
            cfg, stats, sentencepiece_path(root, text_tokenizer), teacher, device
        )
        return obj

    @torch.no_grad()
    def predict_action(self, images, instruction, state, *, steps=10, noise=None):
        row = dict(
            cameras=list(images),
            rgb=list(images.values()),
            instruction=instruction,
            state=state,
        )
        return self.predict_batch([row], steps=steps, noise=noise)

    @torch.no_grad()
    def predict_batch(self, rows, *, steps=10, noise=None):
        if steps < 1:
            raise ValueError("steps must be positive")
        inputs = self.inputs.prepare(rows, training=False)
        device = torch.device(self.inputs.device)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            x = self.model.sample_actions(
                device, **inputs, noise=noise, num_steps=steps
            )
        actions = self.inputs.decode_actions(x)
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Non-finite actions")
        return actions
