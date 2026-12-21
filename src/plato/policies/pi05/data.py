"""Batched PI0.5 inputs, with unaugmented RGB for PLATO."""

from pathlib import Path
from types import SimpleNamespace
import json, os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from ...data.vision import RGBTransform
from ...data.dataset import cameras
from ...tokenizer.modeling import ROLES
from ...tokenizer.processing import preprocess_vggt_images


def sentencepiece_path(root, explicit=None):
    if explicit or os.getenv("PLATO_SENTENCEPIECE"):
        path = Path(explicit or os.environ["PLATO_SENTENCEPIECE"]).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    cache = Path(torch.hub.get_dir()) / "checkpoints" / "paligemma_tokenizer.model"
    for file in [
        root / "paligemma_tokenizer.model",
        root / "tokenizer.model",
        root.parent / "big_vision/paligemma_tokenizer.model",
        cache,
    ]:
        if file.is_file():
            return file
    if os.getenv("HF_HUB_OFFLINE", "0").lower() in ("yes", "1", "true"):
        raise FileNotFoundError(
            "Offline: supply --text-tokenizer /path/to/paligemma_tokenizer.model"
        )
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    torch.hub.download_url_to_file(
        "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
        str(tmp),
        hash_prefix="8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6",
    )
    tmp.replace(cache)
    return cache


def estimate_stats(dataset):
    """Estimate the original experiment's q0.001..q0.999 range on selected episodes."""
    if hasattr(dataset, "_vectors") and hasattr(dataset, "window_count"):
        samples = []
        for i in np.linspace(
            0, len(dataset.episodes) - 1, min(128, len(dataset.episodes)), dtype=int
        ):
            ep = dataset.episodes[i]
            tab = dataset._table(ep.path, vectors_only=True)
            n = dataset.window_count(ep)
            for j in np.linspace(0, n - 1, min(32, n), dtype=int):
                samples.append(dataset._vectors(tab, ep.start + int(j)))
        dataset.tables.clear()
    else:
        samples = [
            (r["state"], r["actions"])
            for r in (
                dataset[int(i)]
                for i in np.linspace(
                    0, len(dataset) - 1, min(512, len(dataset)), dtype=int
                )
            )
        ]
    states, actions = zip(*samples)
    result = {}
    for key, x in [("state", np.stack(states)), ("actions", np.concatenate(actions))]:
        lo, hi = np.quantile(x, [0.001, 0.999], axis=0)
        small = hi - lo < 1e-6
        lo[small] -= 1.0
        hi[small] += 1.0
        result[key] = {"min": lo.tolist(), "delta": (hi - lo).tolist()}
    return result


def load_stats(dataset, root, path=None):
    row = dataset[0]
    dims = {"state": len(row["state"]), "actions": row["actions"].shape[-1]}
    if not all(0 < d <= 32 for d in dims.values()):
        raise ValueError(
            f"pi0.5 requires state and action widths in [1,32], got {dims}"
        )
    if (
        path is None
        and (root / "normalization.json").exists()
        and (root / "pi05.json").exists()
    ):
        path = root / "normalization.json"
    if path is None and hasattr(dataset, "root"):
        candidate = dataset.root / "meta/norm_stats.json"
        if candidate.is_file():
            path = candidate
    if path is None:
        print(
            "No fixed pi0.5 bounds supplied. Estimating q001/q999 from training windows.",
            flush=True,
        )
        raw = estimate_stats(dataset)
    else:
        print("Using fixed pi0.5 normalization", path, flush=True)
        raw = json.loads(Path(path).read_text())
        raw = raw.get("norm_stats", raw)
        if "state" not in raw and len(raw) == 1:
            # Dual-arm statistics use left then right arm order.
            table = next(iter(raw.values()))
            if dims != {"state": 20, "actions": 20}:
                raise ValueError("Expected 20D dual-arm state and relative actions")
            raw = {}
            for field, prefix in (("state", "follow"), ("actions", "master")):
                keys = [
                    f"{prefix}_{side}_{part}"
                    + ("_relative" if field == "actions" and part != "gripper" else "")
                    for side in ("left", "right")
                    for part in ("ee_cartesian_pos", "ee_rotation_6D", "gripper")
                ]
                raw[field] = {
                    "min": np.concatenate([table[k]["q001"] for k in keys]),
                    "delta": np.concatenate([table[k]["delta_001"] for k in keys]),
                }
    stats = {}
    for key, width in dims.items():
        item = raw[key]
        if "q001" in item:
            lo = np.array(item["q001"])
            delta = (
                np.array(item["delta_001"])
                if "delta_001" in item
                else np.array(item["q999"]) - lo
            )
        elif "delta" in item:
            lo = np.array(item["min"])
            delta = np.array(item["delta"])
        elif "q01" in item:
            lo = np.array(item["q01"])
            delta = np.array(item["q99"]) - lo
        else:
            raise ValueError(
                f"{key}: expected q001/delta_001, q001/q999, min/delta or q01/q99"
            )
        if lo.ndim != 1 or delta.shape != lo.shape or len(lo) < width:
            raise ValueError(f"Incorrect normalization width for {key}")
        lo, delta = lo[:width], delta[:width]
        if not np.isfinite([lo, delta]).all() or (delta < 0).any():
            raise ValueError(f"Invalid bounds for {key}")
        constant = delta < 1e-6
        stats[key] = {
            "min": np.where(constant, lo - 1, lo).tolist(),
            "delta": np.where(constant, 2, delta).tolist(),
        }
    return stats


def as_pil(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(np.asarray(image)).convert("RGB")


class Pi05Inputs:
    def __init__(self, cfg, stats, text_path, tokenizer, device):
        import sentencepiece

        self.cfg, self.stats, self.tokenizer, self.device = (
            cfg,
            stats,
            tokenizer,
            device,
        )
        self.text_path = text_path
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(text_path))
        self.augment = RGBTransform(
            dict(
                rotation_degrees=2.5,
                random_resized_crop_scale=(0.8, 1.0),
                random_resized_crop_relative_ratio=(0.9, 1.1),
                color_jitter_brightness=0.3,
                color_jitter_contrast=0.3,
                color_jitter_saturation=0.3,
                color_jitter_hue=0.05,
            )
        )
        self.roles = cfg["roles"]
        self.action_dim = len(stats["actions"]["min"])
        self.horizon = cfg["action_horizon"]

    def normalize(self, key, data):
        stats = self.stats[key]
        if data.shape[-1] != len(stats["min"]) or not np.isfinite(data).all():
            raise ValueError(f"Expected finite {key} with width {len(stats['min'])}")
        return np.clip(
            2 * (data - np.asarray(stats["min"])) / np.asarray(stats["delta"]) - 1,
            -1,
            1,
        ).astype(np.float32)

    def decode_actions(self, x):
        a = self.stats["actions"]
        return (x[..., : self.action_dim].float() + 1) * x.new_tensor(
            a["delta"], dtype=torch.float32
        ) / 2 + x.new_tensor(a["min"], dtype=torch.float32)

    def prompt(self, rows, states, branch):
        length = self.cfg.get("max_token_len", 200)
        tokens = np.zeros((len(rows), length), dtype=np.int64)
        valid = np.zeros_like(tokens, dtype=bool)
        for i, (row, state) in enumerate(zip(rows, states)):
            task = str(row["instruction"]).strip().replace("_", " ").replace("\n", " ")
            text = f"Task: {task}"
            if not self.cfg.get("omit_state", False):
                bins = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
                text += ", State: " + " ".join(map(str, bins))
            ids = self.sp.encode(text + f";\n{branch}: ", add_bos=True)
            if len(ids) > length:
                raise ValueError(f"{branch} prompt exceeds {length} tokens")
            tokens[i, : len(ids)] = ids
            valid[i, : len(ids)] = True
        return torch.from_numpy(tokens).to(self.device), torch.from_numpy(valid).to(
            self.device
        )

    @torch.no_grad()
    def scene(self, views, continuous=False):
        images = torch.stack(
            [
                preprocess_vggt_images([v[k] for k in self.roles], 256, "balanced", 16)
                for v in views
            ]
        )
        roles = [ROLES.index(r) for r in self.roles]
        micro = int(self.cfg.get("encode_micro_batch_size", 2))
        results = []
        for x in images.split(micro):
            encoded = self.tokenizer.encode(x, roles=roles)
            results.append(encoded.pre_vq if continuous else encoded.ids)
        return torch.cat(results, 0)

    def prepare(self, rows, training=True):
        if not rows:
            raise ValueError("Empty batch")
        cfg, device = self.cfg, self.device
        current = [cameras(r) for r in rows]
        if any(set(v) != set(self.roles) for v in current):
            raise ValueError(f"Expected cameras {self.roles}")
        states = self.normalize("state", np.stack([r["state"] for r in rows]))
        lang, pad = self.prompt(rows, states, "Action")
        images, masks = {}, {}
        processed = [
            self.augment(v, training and cfg.get("augment", True)) for v in current
        ]
        # Missing wrists retain their physical slot with a false mask.
        for i, key in enumerate(
            ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        ):
            valid = ROLES[i] in self.roles
            masks[key] = torch.full(
                (len(rows),), valid, dtype=torch.bool, device=device
            )
            if valid:
                frames = [
                    v[ROLES[i]].resize((224, 224), Image.Resampling.BILINEAR)
                    for v in processed
                ]
                images[key] = (
                    torch.from_numpy(np.stack([np.asarray(x) for x in frames]))
                    .to(device)
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255.0
                    * 2.0
                    - 1.0
                )
            else:
                images[key] = torch.zeros(len(rows), 3, 224, 224, device=device)
        obs = SimpleNamespace(
            images=images,
            image_masks=masks,
            tokenized_prompt=lang,
            tokenized_prompt_mask=pad,
            state=F.pad(
                torch.from_numpy(states).to(device), (0, 32 - states.shape[-1])
            ),
        )
        dofs = torch.arange(32, device=device) < self.action_dim
        batch = dict(
            observation=obs, action_dof_mask=dofs.expand(len(rows), self.horizon, 32)
        )
        if cfg["context"]:
            if cfg["context"] != "continuous":
                raise ValueError("Only continuous pre-VQ context is supported")
            batch["scene_context"] = self.scene(current, continuous=True)
        if not training:
            return batch
        actions = self.normalize("actions", np.stack([r["actions"] for r in rows]))
        if actions.shape != (len(rows), self.horizon, self.action_dim):
            raise ValueError("Action horizon or width mismatch")
        batch["actions"] = F.pad(
            torch.from_numpy(actions).to(device), (0, 32 - self.action_dim)
        )
        if cfg["scene_weight"]:
            if any(
                r.get("horizon", cfg["future_offset"]) != cfg["future_offset"]
                for r in rows
            ):
                raise ValueError("Future scene offset mismatch")
            ids, mask = self.prompt(rows, states, "Scene")
            targets = self.scene([cameras(r, True) for r in rows])
            batch["scene_inputs"] = dict(
                prompt_input_ids=ids, prompt_attention_mask=mask, target_ids=targets
            )
        return batch
