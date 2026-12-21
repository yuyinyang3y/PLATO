"""DMuon helpers for Pi0."""

from torch import nn

_PI0_DMUON_TARGET_LEAFS = frozenset(
    {
        # Gemma / SigLIP attention projections (both split and fused names).
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "o_proj",
        "out_proj",
        # Gemma / SigLIP MLP projections (both split and fused names).
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "down_proj",
        "fc1",
        "fc2",
        # Pi0 action/state adapter projections.
        "action_in_proj",
        "action_out_proj",
        "state_proj",
        "time_mlp_in",
        "time_mlp_out",
        "action_time_mlp_in",
        "action_time_mlp_out",
    }
)
_PI0_DMUON_BLOCKED_NAME_PARTS = (
    "embed",
    "embedding",
    "lm_head",
    ".head.",
    "score",
    "classifier",
)


def is_pi0_dmuon_target_param(name: str, param: nn.Parameter) -> bool:
    """Select Pi0 trainable matrix projections for DMuon."""
    if not param.requires_grad or param.ndim != 2 or not name.endswith(".weight"):
        return False
    if any(part in name for part in _PI0_DMUON_BLOCKED_NAME_PARTS):
        return False

    leaf = name.rsplit(".", 1)[0].rsplit(".", 1)[-1]
    if leaf in _PI0_DMUON_TARGET_LEAFS:
        return True

    return leaf == "linear" and "multi_modal_projector" in name


def is_pi0_dmuon_trainable_param(name: str, param: nn.Parameter) -> bool:
    del name
    return bool(param.requires_grad)


def pi0_pure_dmuon_route_hint(name: str, param: nn.Parameter) -> str | None:
    if not param.requires_grad:
        return None
    if is_pi0_dmuon_target_param(name, param):
        return "muon"
    if param.ndim == 2 and any(part in name for part in _PI0_DMUON_BLOCKED_NAME_PARTS):
        return "sharded_adamw"
    return "adamw"
