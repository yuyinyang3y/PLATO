import torch, hashlib, math


def _token_hash_normal_rows(
    token_strings,
    hidden_size: int,
    *,
    seed: int,
    mean: torch.Tensor,
    std: float,
) -> torch.Tensor:
    """Generate stateless normal rows keyed only by token string and seed."""
    if mean.device.type != "cpu" or mean.dtype != torch.float32:
        mean = mean.detach().to(device="cpu", dtype=torch.float32)
    modulus = 2_147_483_647
    token_seeds = []
    for token in token_strings:
        digest = hashlib.sha256(f"{int(seed)}:{token}".encode("utf-8")).digest()
        token_seeds.append((int.from_bytes(digest[:8], "little") % (modulus - 1)) + 1)
    seeds = torch.tensor(token_seeds, dtype=torch.int64).unsqueeze(1)
    dims = torch.arange(hidden_size, dtype=torch.int64).unsqueeze(0) + 1
    # Two independent Park-Miller-style uniforms. Products stay inside int64
    # for the supported vocabulary/hidden sizes, avoiding platform overflow.
    x1 = (seeds * 48_271 + dims * 69_621) % modulus
    x2 = (seeds * 40_692 + dims * 31_337 + 17) % modulus
    u1 = (x1.to(torch.float32) + 0.5) / float(modulus)
    u2 = (x2.to(torch.float32) + 0.5) / float(modulus)
    normal = torch.sqrt(-2.0 * torch.log(u1.clamp_min(1e-7))) * torch.cos(
        (2.0 * math.pi) * u2
    )
    return mean.unsqueeze(0) + float(std) * normal


def scene_vocabulary():
    return (
        ["<|scene|>", "<|scene_start|>"]
        + [f"<|scene_l0_{i}|>" for i in range(16384)]
        + ["<|scene_end|>"]
    )


@torch.no_grad()
def initialize_scene_rows(model, tokenizer, seed):
    """Reset only the scene vocabulary, even when the checkpoint already has it."""
    names = scene_vocabulary()
    ids = tokenizer.convert_tokens_to_ids(names)
    if ids != list(range(248084, 264471)):
        raise ValueError("Unexpected scene vocabulary layout")
    weight = model.get_input_embeddings().weight
    if len(weight) != len(tokenizer):
        raise ValueError("Embedding table and tokenizer size disagree")
    # The original text model has 248320 rows before adding the scene vocabulary.
    mean = weight[:248320].mean(dim=0, dtype=torch.float32).cpu()
    std = float(getattr(model.config.text_config, "initializer_range", 0.02))
    for start in range(0, len(names), 128):
        block = _token_hash_normal_rows(
            names[start : start + 128], weight.shape[1], seed=seed, mean=mean, std=std
        )
        first = ids[start]
        weight[first : first + len(block)].copy_(block)
    model.tie_weights()
