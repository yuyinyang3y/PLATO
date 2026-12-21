"""Transfer a pretraining checkpoint into a task-specific policy."""

import json
import random

import numpy as np
import torch
from scipy.fft import dct
from tokenizers import Tokenizer
from torch import nn

from ..data.dataset import cameras
from ..data.libero_aug import LiberoAugmentation
from ..integration.attention_mask import branch_masks
from ..integration.context import ContinuousContext
from ..policies.walloss.policy import prompt, vectors
from ..data.vision import RGBTransform
from ..tokenizer.processing import preprocess_vggt_images
from ..tokenizer.modeling import ROLES
from .initialization import initialize_scene_rows, scene_vocabulary
from .flow import expand_flow


def read(p):
    return json.loads(p.read_text())


def configure_policy(policy, cfg, folder):
    model = policy.model
    target = cfg.get("policy_layout", cfg["benchmark"])
    if folder.name == "walloss" and not cfg.get("policy_layout"):
        raise ValueError(
            "The custom Wall-OSS recipe requires a dataset YAML with policy_layout"
        )
    if policy.info["benchmark"] != "pretrain":
        raise ValueError("Start with a pretraining model")
    if cfg["pretrained"] and policy.info["name"] != cfg["pretrained"]:
        raise ValueError(f"Expected {cfg['pretrained']}, got {policy.info['name']}")
    if cfg.get("policy_layout"):
        folder = folder.parent / target
    task = read(folder / "task.json")
    task["action_horizon"] = task["action_horizon_flow"] = cfg["action_horizon"]
    policy.info.update(
        benchmark=target,
        task=task,
        context=cfg["context"],
        base=policy.info["name"],
        name=cfg["output_model"],
        training_seed=cfg["seed"],
        scene_loss_weight=cfg["scene_weight"],
        normalization_key=dict(libero="libero_all", robocasa="robocasa").get(
            target, "robotwin_agilex"
        ),
        cameras=["head", "right_wrist"]
        if target == "libero"
        else ["head", "left_wrist", "right_wrist"],
    )
    if cfg.get("camera_roles"):
        policy.info["cameras"] = cfg["camera_roles"]
    if cfg.get("robot_name"):
        policy.info.update(robot_name=cfg["robot_name"], prompt_fps=cfg["prompt_fps"])
    tokenizer = policy.processor.tokenizer
    expand_vocab = len(tokenizer) == 250132 and (
        target != "pretrain" or cfg["scene_weight"]
    )
    if expand_vocab:
        # Insert the scene vocabulary before the FAST action tokens.
        spec = json.loads(tokenizer.backend_tokenizer.to_str())
        actions = spec["added_tokens"][-2048:]
        scene = scene_vocabulary()
        template = spec["added_tokens"][-1]
        for i, item in enumerate(actions):
            assert item["content"] == f"<|action_token_{i}|>"
            item["id"] = 264471 + i
        spec["added_tokens"][-2048:] = [
            dict(template, id=248084 + i, content=t) for i, t in enumerate(scene)
        ] + actions
        tokenizer._tokenizer = Tokenizer.from_str(json.dumps(spec))
        assert tokenizer.convert_tokens_to_ids("<|action_token_0|>") == 264471
        embedding = model.resize_token_embeddings(266519, mean_resizing=False)
        # Resizing in place leaves the old gradient shape cached if the base
        # already ran a forward pass. Rebind before tying and building the optimizer.
        embedding.weight = nn.Parameter(
            embedding.weight.detach(), requires_grad=embedding.weight.requires_grad
        )
    # Continuing a 70k pretraining run must retain the learned scene head.
    if expand_vocab or (
        cfg["benchmark"] != "pretrain" and cfg.get("init_scene", False)
    ):
        initialize_scene_rows(model, tokenizer, cfg["seed"])
    if cfg["context"]:
        model.scene_register_projector = ContinuousContext(
            2048, init_seed=cfg.get("projector_init_seed", 10240)
        ).to(policy.device)
    model.sequence_layout = (
        "current_scene_context" if cfg["context"] else "action_then_scene_isolated"
    )
    model.config.update_model_config(
        dict(
            **task,
            num_flow_samples=cfg["flow_samples"],
            action_start_token="<|action_start|>",
            sequence_layout=model.sequence_layout,
            ar_loss_weight=cfg["ar_weight"],
            flow_loss_weight=cfg["flow_weight"],
            scene_loss_weight=cfg["scene_weight"],
            attn_implementation=cfg.get("attention", "sdpa"),
        )
    )
    stats = cfg.get("policy_stats") or read(folder / "normalization.json")
    model.set_normalizer(
        vectors(stats, "action").to(policy.device),
        vectors(stats, "propri").to(policy.device),
    )
    policy.stats = stats
    return policy


class PolicyTrainer(nn.Module):
    def __init__(self, policy, cfg, folder):
        super().__init__()
        self.cfg = cfg
        self.policy = configure_policy(policy, cfg, folder)
        self.net = self.policy.model
        self.layout = self.policy.info["benchmark"]
        if cfg.get("policy_layout"):
            folder = folder.parent / self.layout
        self.fast = Tokenizer.from_file(
            str(policy.path / "action_tokenizer/tokenizer.json")
        )
        self.fast_config = read(policy.path / "action_tokenizer/processor_config.json")
        self.libero_aug = LiberoAugmentation() if self.layout == "libero" else None
        self.augment = read(folder / "augmentation.json")

        self.image_transform = RGBTransform(self.augment, factor=32)
        self.action_stats = vectors(policy.stats, "action").to(policy.device)
        self.state_stats = vectors(policy.stats, "propri").to(policy.device)
        if cfg.get("gradient_checkpointing", False):
            self.net.gradient_checkpointing_enable()

    def _scene(self, rows, future):
        roles = self.policy.info["cameras"]
        x = torch.stack(
            [
                preprocess_vggt_images([views[k] for k in roles], 256, "balanced", 16)
                for views in (cameras(row, future) for row in rows)
            ]
        )
        parts = []
        for batch in x.split(self.cfg.get("encode_micro_batch_size", 3)):
            out = self.policy.tokenizer.encode(
                batch, roles=[ROLES.index(k) for k in roles]
            )
            parts.append(out.ids if future else out.pre_vq)
        return torch.cat(parts)

    def prepare(self, rows):
        cfg, p = self.cfg, self.policy
        device = p.device
        h, k = cfg["action_horizon"], cfg["flow_samples"]
        width = {"libero": 7, "robocasa": 10, "robotwin": 20}.get(self.layout, 26)
        offset = 10 if self.layout == "robocasa" else 0
        keys = [row.get("norm_key", p.info["normalization_key"]) for row in rows]

        def vectors_for(key, shape):
            # A custom batch can mix native vectors and already padded vectors.
            # Assign each row to its physical slot before the single transfer.
            data = np.zeros((*shape, 26), dtype=np.float32)
            for i, row in enumerate(rows):
                value = np.asarray(row[key])
                if value.shape == (*shape[1:], 26):
                    data[i] = value
                elif value.shape == (*shape[1:], width):
                    data[i, ..., offset : offset + width] = value
                else:
                    raise ValueError(
                        f"Expected {key} shaped {shape} x {width} or padded 26"
                    )
            return torch.as_tensor(data, device=device)

        n = len(rows)
        masks = torch.zeros(n, 26, device=device)
        masks[:, offset : offset + width] = 1
        for i, row in enumerate(rows):
            if row.get("mask") is not None:
                masks[i] = torch.as_tensor(row["mask"], device=device)
            if (
                cfg["future_offset"]
                and int(row.get("horizon", cfg["future_offset"]))
                != cfg["future_offset"]
            ):
                raise ValueError("Unexpected future supervision offset")
        states = self.state_stats.normalize_data(vectors_for("state", (n,)), keys)
        actions = self.action_stats.normalize_data(vectors_for("actions", (n, h)), keys)
        # FAST encodes only active columns, independently for each robot.
        # The Flow branch retains the padded action layout and DOF mask.
        active = masks.detach().bool().cpu().numpy()
        if not active.any(axis=1).all():
            raise ValueError(
                "FAST requires at least one active action dimension per row"
            )
        # The time-domain DCT acts independently on each column. Keep the
        # batched transform, then select valid columns before BPE flattening.
        coeff = np.round(
            dct(actions.detach().float().cpu().numpy(), axis=1, norm="ortho")
            * self.fast_config["scale"]
        )
        chars = [
            np.maximum(
                row[:, valid].reshape(-1) - self.fast_config["min_token"], 0
            ).astype(int)
            for row, valid in zip(coeff, active)
        ]
        fast = self.fast.encode_batch(["".join(map(chr, x)) for x in chars])
        target = self._scene(rows, True).tolist() if cfg["scene_weight"] else None
        dummy = (
            not cfg["scene_weight"]
            and not cfg["context"]
            and cfg["benchmark"] in ("robotwin", "robocasa", "libero")
        )
        adaptive = cfg.get("adaptive_num_flow_samples") or {}
        initial_k = 1 if adaptive.get("enabled") else k
        texts, images = [], []
        for i, row in enumerate(rows):
            frames = cameras(row)
            if self.libero_aug:
                frames["head"] = self.libero_aug(frames["head"], random.getrandbits(32))
            processed = self.image_transform(frames)
            images.extend(processed[k] for k in p.info["cameras"])
            text = prompt(
                p.info, str(row["instruction"]), states[i], masks[i], train=True
            )
            text += (
                "<|action_start|>"
                + "".join(f"<|action_token_{a}|>" for a in fast[i].ids)
                + "<|im_end|>\n"
            )
            if target is not None or dummy:
                codes = target[i] if target is not None else [0] * 128
                text += (
                    "<|scene_start|>"
                    + "".join(f"<|scene_l0_{a}|>" for a in codes)
                    + "<|scene_end|>"
                )
            texts.append(text + "<|action|>" * (h * initial_k))
        data = p.processor(
            text=texts,
            images=images,
            padding=True,
            padding_side="right",
            return_tensors="pt",
        )
        if adaptive.get("enabled"):
            k, selected = expand_flow(
                data,
                horizon=h,
                budget=cfg["drop_seq_length"],
                minimum=adaptive["min"],
                maximum=adaptive["max"],
                action_id=p.processor.tokenizer.convert_tokens_to_ids("<|action|>"),
                pad_id=p.processor.tokenizer.pad_token_id,
                views=len(p.info["cameras"]),
            )
            if len(selected) != n:
                rows = [rows[j] for j in selected.tolist()]
                keys = [keys[j] for j in selected.tolist()]
                n = len(rows)
                selected = selected.to(device)
                actions, states, masks = (
                    x.index_select(0, selected) for x in (actions, states, masks)
                )
        self.effective_batch_size = n
        self.effective_flow_samples = k
        batch = {
            key: data[key].to(device)
            for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        }
        # Build variable-length boundaries before transferring masks.
        ids = data["input_ids"]
        tid = p.processor.tokenizer.convert_tokens_to_ids
        labels, pos = branch_masks(
            ids,
            tid("<|action_start|>"),
            tid("<|im_end|>"),
            tid("<|scene_start|>") if target is not None or dummy else None,
            tid("<|scene_end|>") if target is not None or dummy else None,
            tid("<|action|>"),
            h,
        )
        labels = labels.to(device)
        pos = {k: v.to(device) for k, v in pos.items()}
        pos["padding_positions"] = ~batch["attention_mask"].bool()
        if cfg["context"]:
            batch["plato_context"] = self._scene(rows, False)
            batch["external_context_positions"] = batch["input_ids"].eq(
                tid("<|scene|>")
            )
        times = (1 - torch.distributions.Beta(1.5, 1.0).sample((n, k))) * 0.999
        batch.update(
            labels=labels,
            positional_masks=pos,
            action_chunk=actions.repeat(1, k, 1),
            proprioception=states[:, None],
            agent_pos_mask=masks[:, None],
            dataset_names=keys,
            sample_time=times.to(device).repeat_interleave(h, dim=1),
            dof_mask=masks[:, None].expand(n, h * k, 26).contiguous(),
            use_cache=False,
        )
        return batch

    def forward(self, rows, step=0):
        if isinstance(rows, dict):
            rows = [rows]
        batch = self.prepare(rows)
        return self.net(**batch).loss.mean()
