"""Portable Wall-OSS policy loader, benchmark input packing and Flow sampling."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoProcessor

from ...integration.context import ContinuousContext
from ...loading import resolve
from .core.action.normalizer import Normalizer
from .qwen3_5 import Qwen3_5Config, Qwen3_5_VLAForConditionalGeneration


def vectors(stats, prefix):
    def field(key):
        base = f"normalizer_{prefix}.{key}."
        return {k[len(base) :]: v for k, v in stats.items() if k.startswith(base)}

    return Normalizer.from_vectors(field("min"), field("delta"))


class WallModel(Qwen3_5_VLAForConditionalGeneration):
    def forward(self, *args, plato_context=None, **kwargs):
        if plato_context is not None:
            kwargs["external_context_embeddings"] = self.scene_register_projector(
                plato_context
            )
        return super().forward(*args, **kwargs)

    def inject_register_context_for_inference(
        self, *, input_ids, inputs_embeds, attention_mask, vggt_images, view_valid
    ):
        if not hasattr(self, "scene_register_projector"):
            return inputs_embeds, attention_mask
        if vggt_images is None:
            raise ValueError("This policy needs a current scene representation")
        pos = input_ids == self.processor.tokenizer.convert_tokens_to_ids("<|scene|>")
        projected = self.scene_register_projector(vggt_images).to(inputs_embeds)
        if not torch.all(pos.sum(1) == projected.shape[1]):
            raise ValueError("Context length does not match the prompt")
        return inputs_embeds.masked_scatter(pos[..., None], projected), attention_mask


def make_model(path, info, processor, *, num_flow_samples=1, attention="sdpa"):
    config = Qwen3_5Config.from_dict(json.loads((path / "config.json").read_text()))
    config.update_model_config(
        dict(
            **info["task"],
            num_flow_samples=num_flow_samples,
            sequence_layout="current_scene_context"
            if info["context"]
            else "action_then_scene_isolated",
            action_start_token="<|action_start|>",
            scene_loss_weight=info["scene_loss_weight"],
            ar_loss_weight=1.0,
            flow_loss_weight=10.0,
            attn_implementation=attention,
        )
    )
    model = WallModel(config, processor, None)
    # Checkpoints retain the continuous state projection even with a discretized prompt.
    ap = model.action_preprocessor
    if not hasattr(ap, "propri_proj"):
        ap.propri_proj = torch.nn.Linear(
            2 * ap.propri_dim, ap.state_hidden_size, bias=False
        )
    if info["context"]:
        model.scene_register_projector = ContinuousContext(
            config.text_config.hidden_size
        )
    stats = json.loads((path / "normalization.json").read_text())
    model.set_normalizer(vectors(stats, "action"), vectors(stats, "propri"))
    return model


def prompt(info, instruction, state, mask, *, train=False):
    key = info["benchmark"]
    robot = "Single Franka" if key in ("libero", "robocasa") else "Double AgileX"
    names = {
        "head": "front view",
        "left_wrist": "left wrist view",
        "right_wrist": "right wrist view",
    }
    cams = [names[k] for k in info["cameras"]]
    robot = info.get("robot_name", robot)
    hz = info.get("prompt_fps", 10 if key == "libero" else 32)
    mode = "Abs" if key in ("libero", "robocasa") else "Rel"
    system = (
        "<|im_start|>system\nYou are an embodied vision-language-action (VLA) model "
        "controlling the robot with language instructions."
        f"\n Embodiment: {robot}\n Camera Setup:"
        + "".join(f" {n}," for n in cams)
        + f"\n Frequency: {hz}HZ\n Action Space: {mode} EEF\n<|im_end|>\n"
    )
    observation = "<|im_start|>user\nObservation:" + "".join(
        f" {c}: <|vision_start|><|image_pad|><|vision_end|>" for c in cams
    )
    state_text = "<|propri|>"
    if info["task"]["use_state_string_representation"]:
        bins = (
            np.digitize(
                state.detach().float().cpu().numpy(), np.linspace(-1, 1, 257)[:-1]
            )
            - 1
        )
        if train:
            dims = {"robotwin": [2, 9, 12, 19], "robocasa": [12, 19]}.get(key, [])
            for dim in dims:
                if np.random.random() < 0.5:
                    bins[dim] = -1
        state_text = " ".join(map(str, bins[mask.bool().cpu().numpy()]))
        if train and np.random.random() < 0.01:
            state_text = ""
    # The LIBERO Context training processor formats a single task as "Task".
    # Keep the deployed prompt of existing context checkpoints at inference.
    label = (
        "Instruction" if info["context"] and not (train and key == "libero") else "Task"
    )
    text = " ".join(instruction.split())
    return (
        system
        + observation
        + f"\n{label}: {text}\nPredict the next action in robot action.\n"
        f"Proprioception: {state_text}\n<|im_end|>\n<|im_start|>assistant\n"
        + ("<|scene|>" * 128 if info["context"] else "")
    )


def resize(image):
    im = (
        image.convert("RGB")
        if isinstance(image, Image.Image)
        else Image.fromarray(np.asarray(image)).convert("RGB")
    )
    wh = [max(32, round(7 * d / max(im.size)) * 32) for d in im.size]
    return im.resize(wh, Image.Resampling.BICUBIC)


class PLATOPolicy:
    @classmethod
    def from_pretrained(
        cls,
        source,
        *,
        device="cpu",
        tokenizer=None,
        vggt_path=None,
        revision=None,
        num_flow_samples=1,
        attention="sdpa",
    ):
        obj = cls()
        obj.path = path = resolve(source, revision=revision)
        obj.device = torch.device(device)
        obj.info = info = json.loads((path / "policy_config.json").read_text())
        obj.processor = AutoProcessor.from_pretrained(
            path / "processor", local_files_only=True
        )
        obj.processor.tokenizer.padding_side = "left"
        from accelerate import init_empty_weights

        with init_empty_weights(include_buffers=False):
            model = make_model(
                path,
                info,
                obj.processor,
                num_flow_samples=num_flow_samples,
                attention=attention,
            )
        index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        weights = {}
        for shard in sorted(set(index.values())):
            if Path(shard).name != shard:
                raise ValueError("Invalid shard name")
            weights.update(load_file(str(path / shard)))
        if set(weights) != set(index):
            raise ValueError("Invalid checkpoint index")
        weights["lm_head.weight"] = weights["model.language_model.embed_tokens.weight"]
        if len(obj.processor.tokenizer) != weights["lm_head.weight"].shape[0]:
            raise ValueError("The processor does not match the checkpoint vocabulary")
        model.load_state_dict(weights, strict=True, assign=True)
        model.tie_weights()
        obj.model = model.to(device).eval()
        obj.tokenizer = None
        if info["context"] or tokenizer:
            from ...tokenizer.modeling import PLATOTokenizer

            if tokenizer is None:
                tokenizer = (
                    path.parent / "PLATO-Tokenizer"
                    if Path(source).is_dir()
                    else str(source).split("/")[0] + "/PLATO-Tokenizer"
                )
            obj.tokenizer = (
                tokenizer
                if isinstance(tokenizer, PLATOTokenizer)
                else PLATOTokenizer.from_pretrained(
                    tokenizer, device=device, vggt_path=vggt_path, decoder=False
                )
            )
        return obj

    def prepare(
        self,
        images,
        instruction,
        state,
        *,
        mask=None,
        suffix=None,
        norm_key=None,
        context_images=None,
    ):
        info, device = self.info, self.device
        norm_key = norm_key or info["normalization_key"]
        h = info["task"]["action_horizon"]
        indices = {"libero": slice(0, 7), "robocasa": slice(10, 20)}.get(
            info["benchmark"], slice(0, 20)
        )
        vector = torch.as_tensor(state, device=device, dtype=torch.float32).flatten()
        state = torch.zeros(26, device=device)
        if not torch.isfinite(vector).all():
            raise ValueError("Robot state contains non-finite values")
        if vector.numel() not in (26, state[indices].numel()):
            raise ValueError(
                f"Expected {state[indices].numel()} active or 26 padded state entries"
            )
        if vector.numel() == 26:
            state[:] = vector
        else:
            state[indices] = vector
        valid = torch.zeros_like(state)
        valid[indices] = 1
        if mask is not None:
            valid[:] = torch.as_tensor(mask, device=device).reshape(26)
        norm = self.model.action_preprocessor.normalizer_propri.normalize_data(
            state[None], [norm_key]
        )
        text = prompt(info, instruction, norm[0], valid, train=suffix is not None)
        ordered = {k: images[k] for k in info["cameras"]}
        data = self.processor(
            text=[text + ("<|action|>" * h if suffix is None else suffix)],
            images=[resize(i) for i in ordered.values()],
            return_tensors="pt",
        )
        out = {
            k: v.to(device)
            for k, v in data.items()
            if k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        }
        out.update(
            proprioception=norm[:, None],
            agent_pos_mask=valid[None, None],
            dataset_names=[norm_key],
            dof_mask=valid[None, None].expand(1, h, 26),
        )
        if info["context"]:
            out["vggt_images"] = self.tokenizer.encode(context_images or ordered).pre_vq
        return out

    @torch.no_grad()
    def predict_action(
        self,
        images,
        instruction,
        state,
        *,
        init_noise=None,
        steps=10,
        raw=False,
        **kwargs,
    ):
        batch = self.prepare(images, instruction, state, **kwargs)
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            out = self.model.generate_flow_action(
                **batch,
                action_horizon=self.info["task"]["action_horizon"],
                action_dim=26,
                init_noise=init_noise,
                num_inference_timesteps=steps,
            )
        actions = out["predict_action"].float()
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Non-finite Flow prediction")
        return actions if raw else actions[:, :, batch["dof_mask"][0, 0].bool()]
