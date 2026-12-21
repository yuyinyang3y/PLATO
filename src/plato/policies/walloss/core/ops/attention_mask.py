import logging

import torch

logger = logging.getLogger(__name__)

# ops is the sole boundary that touches xcompute: import the kernels directly
# here (capability-based — present in the loaded build => used) and expose the
# operators (kernel + PyTorch fallback) so higher layers import only from ops.
try:
    from plato.training.kernels import use_xcompute

    if not use_xcompute():
        raise ImportError
    from xcompute import (
        qwen35_update_joint_attention_flash_mask as _xcompute_update_flash_mask,
        qwen35_update_position_ids as _xcompute_update_position_ids,
    )
except Exception:
    _xcompute_update_flash_mask = None
    _xcompute_update_position_ids = None


def _handle_xcompute_attention_mask_error(exc):
    # Never swallow silently: an intermittently failing kernel degrading to the
    # slow path must be visible in logs.
    logger.warning(
        "xcompute attention-mask kernel failed (%s); using PyTorch fallback", exc
    )


def find_first_last_ones(tensor):
    """
    Input: tensor of shape (bs, seq_len) containing 0s and 1s
    Output: (first_indices, last_indices), each of shape (bs,)
    first_indices[i] is the first index of 1 in batch i, or -1 if none exists
    last_indices[i] is the last index of 1 in batch i, or -1 if none exists
    """
    bs, seq_len = tensor.shape
    masks = tensor == 1
    has_ones = masks.any(dim=1)

    first = torch.full((bs,), -1, dtype=torch.long, device=tensor.device)
    last = first.clone()

    # Compute the first index of 1
    first[has_ones] = torch.argmax(masks[has_ones].float(), dim=1)

    # Compute the last index of 1
    flipped_masks = masks.flip(dims=[1])
    last_argmax = torch.argmax(flipped_masks[has_ones].float(), dim=1)
    last[has_ones] = seq_len - 1 - last_argmax

    return first, last


def _has_isolated_branch_layout(positional_masks):
    return bool(
        positional_masks is not None
        and "action_branch_positions" in positional_masks
        and "scene_branch_positions" in positional_masks
    )


def _has_dual_action_scene_layout(positional_masks):
    return bool(
        _has_isolated_branch_layout(positional_masks)
        and "conditioned_action_branch_positions" in positional_masks
    )


def build_cached_causal_flash_mask(
    attention_mask,
    cache_position,
    *,
    batch_size,
    query_length,
    key_length,
    device,
):
    """Build FlashMask bounds for a causal KV-cache decoding step.

    FlashMask stores one visible query-row interval ``[UTE, LTS)`` per key.
    During prefill ``Q == K`` and the normal joint-mask builder provides those
    bounds.  During cached generation, however, the current input contains only
    ``Q`` new tokens while K/V contain the entire prefix.  Reusing a Q-wide mask
    in that case is invalid and, more importantly, does not describe the same
    causal graph as the full training sequence.

    This helper expresses the exact slice of the full causal graph for the
    current absolute ``cache_position`` values.  A left-padding key is encoded
    as an empty interval.
    """
    if cache_position is None:
        raise ValueError("cached FlashMask requires cache_position")
    if query_length < 1 or key_length < 1:
        raise ValueError(
            "cached FlashMask requires positive query/key lengths, got "
            f"Q={query_length}, K={key_length}"
        )

    query_positions = cache_position.to(device=device, dtype=torch.long).reshape(-1)
    if query_positions.numel() != query_length:
        raise ValueError(
            "cache_position length must match the cached query length, got "
            f"{query_positions.numel()} and {query_length}"
        )

    key_positions = torch.arange(key_length, device=device, dtype=torch.long)
    visible = key_positions[:, None] <= query_positions[None, :]
    has_visible = visible.any(dim=-1)
    first_visible = visible.to(torch.int32).argmax(dim=-1).to(torch.int32)

    # FlashMask visibility is: row < LTS and row >= UTE.
    lts = torch.full(
        (batch_size, key_length), query_length, device=device, dtype=torch.int32
    )
    ute = first_visible.unsqueeze(0).expand(batch_size, -1).clone()
    no_visible = ~has_visible.unsqueeze(0).expand_as(lts)
    lts[no_visible] = 0
    ute[no_visible] = query_length

    if attention_mask is not None:
        if attention_mask.ndim != 2:
            raise ValueError(
                "cached FlashMask expects a 2D padding mask, got shape "
                f"{tuple(attention_mask.shape)}"
            )
        if attention_mask.shape != (batch_size, key_length):
            raise ValueError(
                "cached FlashMask padding mask must match the complete KV "
                f"shape {(batch_size, key_length)}, got "
                f"{tuple(attention_mask.shape)}"
            )
        invalid_keys = ~attention_mask.to(device=device, dtype=torch.bool)
        lts[invalid_keys] = 0
        ute[invalid_keys] = query_length

    return torch.stack((lts, ute), dim=-1).unsqueeze(1)


def select_direct_isolated_flow_sequence(
    input_ids,
    attention_mask,
    inputs_embeds,
    position_ids,
    positional_masks,
):
    """Select ``P + F`` from a physical isolated reasoning/Flow batch."""
    if (
        input_ids is None
        or positional_masks is None
        or "action_branch_positions" not in positional_masks
        or "scene_branch_positions" not in positional_masks
    ):
        return (
            input_ids,
            attention_mask,
            inputs_embeds,
            position_ids,
            positional_masks,
        )

    action = positional_masks["action_branch_positions"].bool()
    scene = positional_masks["scene_branch_positions"].bool()
    if action.shape != input_ids.shape or scene.shape != input_ids.shape:
        raise ValueError("isolated Flow branch masks must match input_ids")
    conditioned = positional_masks.get("conditioned_action_branch_positions")
    if conditioned is not None:
        conditioned = conditioned.bool()
        if conditioned.shape != input_ids.shape:
            raise ValueError("conditioned Action mask must match input_ids")
    else:
        conditioned = torch.zeros_like(action)
    keep = ~(action | scene | conditioned)
    kept_lengths = keep.sum(dim=1)
    if not bool((kept_lengths == kept_lengths[0]).all()):
        raise ValueError(
            "direct isolated Flow inference requires equal post-strip "
            f"sequence lengths, got {kept_lengths.tolist()}"
        )
    batch_size = input_ids.shape[0]
    kept_length = int(kept_lengths[0].item())

    def select_sequence(value):
        if value is None:
            return None
        if value.shape[:2] != input_ids.shape:
            raise ValueError(
                "isolated Flow sequence tensor must start with [B,S], got "
                f"{tuple(value.shape)} vs {tuple(input_ids.shape)}"
            )
        tail = value.shape[2:]
        expanded_keep = keep.reshape(*keep.shape, *([1] * len(tail))).expand_as(value)
        return value[expanded_keep].reshape(batch_size, kept_length, *tail)

    compact_input_ids = select_sequence(input_ids)
    attention_mask = select_sequence(attention_mask)
    inputs_embeds = select_sequence(inputs_embeds)
    if position_ids is not None:
        if position_ids.ndim != 3 or position_ids.shape[1:] != keep.shape:
            raise ValueError("isolated Flow position_ids must have shape [lanes,B,S]")
        flow_block_id = positional_masks.get("flow_block_id")
        if flow_block_id is None:
            raise ValueError(
                "direct isolated Flow inference with position_ids requires "
                "flow_block_id"
            )
        # Rebase with the full training metadata *before* removing Action.  If
        # callers supply positions computed for P+A+S+F, this preserves the
        # Action-BOS anchor instead of treating the late physical Flow offset
        # as its direct-inference position.
        if _has_dual_action_scene_layout(positional_masks):
            position_ids = _update_dual_action_scene_position_ids(
                position_ids, flow_block_id >= 0, positional_masks
            )
        else:
            position_ids = _update_isolated_branch_position_ids(
                position_ids,
                flow_block_id >= 0,
                positional_masks,
            )
        position_ids = torch.stack(
            [position_ids[:, row, keep[row]] for row in range(batch_size)],
            dim=1,
        )

    compact_masks = {}
    for key, value in positional_masks.items():
        if torch.is_tensor(value) and value.shape == keep.shape:
            compact_masks[key] = select_sequence(value)
        else:
            compact_masks[key] = value
    return (
        compact_input_ids,
        attention_mask,
        inputs_embeds,
        position_ids,
        compact_masks,
    )


def _isolated_branch_visibility(
    moe_token_types,
    positional_masks,
    *,
    attention_mask=None,
):
    """Materialize the exact Prompt/Action/Scene/Flow visibility contract.

    This is the reference used by SDPA and tests.  FlashMask uses the same
    contract in compact per-key interval form below.
    """
    action = positional_masks["action_branch_positions"].bool()
    scene = positional_masks["scene_branch_positions"].bool()
    flow = moe_token_types.bool()
    if action.shape != scene.shape or action.shape != flow.shape:
        raise ValueError(
            "isolated branch masks must share [B,S] shape: "
            f"action={tuple(action.shape)}, scene={tuple(scene.shape)}, "
            f"flow={tuple(flow.shape)}"
        )
    if bool((action & scene | action & flow | scene & flow).any()):
        raise ValueError("Action, Scene, and Flow branch masks must be disjoint")

    padding = positional_masks.get("padding_positions")
    valid = torch.ones_like(action)
    if padding is not None:
        valid &= ~padding.bool()
    if attention_mask is not None and attention_mask.dim() == 2:
        valid &= attention_mask.bool()
    valid_flow = positional_masks.get("valid_flow_action_positions")
    if valid_flow is not None:
        valid &= ~(flow & ~valid_flow.bool())

    prompt = valid & ~(action | scene | flow)
    batch_size, seq_len = action.shape
    positions = torch.arange(seq_len, device=action.device)
    causal = positions.view(1, seq_len, 1) >= positions.view(1, 1, seq_len)

    prompt_query = prompt[:, :, None]
    action_query = action[:, :, None]
    scene_query = scene[:, :, None]
    flow_query = flow[:, :, None]
    prompt_key = prompt[:, None, :]
    action_key = action[:, None, :]
    scene_key = scene[:, None, :]
    flow_key = flow[:, None, :]

    visible = prompt_query & prompt_key & causal
    visible |= action_query & (prompt_key | (action_key & causal))
    visible |= scene_query & (prompt_key | (scene_key & causal))

    flow_block_id = positional_masks.get("flow_block_id")
    if bool(flow.any()):
        if flow_block_id is None:
            raise ValueError("isolated branch Flow attention requires flow_block_id")
        same_flow_block = flow_block_id[:, :, None] == flow_block_id[:, None, :]
        visible |= flow_query & (prompt_key | (flow_key & same_flow_block))

    visible &= valid[:, :, None] & valid[:, None, :]
    return visible


def _dual_action_scene_visibility(
    moe_token_types,
    positional_masks,
    *,
    attention_mask=None,
):
    """Reference visibility for Scene-conditioned Action layouts.

    ``direct`` may be empty for the single-AR ``Scene -> Action -> Flow``
    layout.  In both forms the conditioned Action reads Scene, while Flow sees
    Prompt and its own Flow block only.
    """
    direct = positional_masks["action_branch_positions"].bool()
    scene = positional_masks["scene_branch_positions"].bool()
    conditioned = positional_masks["conditioned_action_branch_positions"].bool()
    flow = moe_token_types.bool()
    masks = (direct, scene, conditioned, flow)
    if any(mask.shape != direct.shape for mask in masks):
        raise ValueError("dual Action/Scene masks must share [B,S] shape")
    occupied = torch.zeros_like(direct)
    for mask in masks:
        if bool((occupied & mask).any()):
            raise ValueError("dual Action/Scene branch masks must be disjoint")
        occupied |= mask

    valid = torch.ones_like(direct)
    padding = positional_masks.get("padding_positions")
    if padding is not None:
        valid &= ~padding.bool()
    if attention_mask is not None and attention_mask.dim() == 2:
        valid &= attention_mask.bool()
    valid_flow = positional_masks.get("valid_flow_action_positions")
    if valid_flow is not None:
        valid &= ~(flow & ~valid_flow.bool())

    prompt = valid & ~occupied
    seq_len = direct.shape[1]
    positions = torch.arange(seq_len, device=direct.device)
    causal = positions.view(1, seq_len, 1) >= positions.view(1, 1, seq_len)

    prompt_q, prompt_k = prompt[:, :, None], prompt[:, None, :]
    direct_q, direct_k = direct[:, :, None], direct[:, None, :]
    scene_q, scene_k = scene[:, :, None], scene[:, None, :]
    conditioned_q = conditioned[:, :, None]
    conditioned_k = conditioned[:, None, :]
    flow_q, flow_k = flow[:, :, None], flow[:, None, :]

    visible = prompt_q & prompt_k & causal
    visible |= direct_q & (prompt_k | (direct_k & causal))
    visible |= scene_q & (prompt_k | (scene_k & causal))
    visible |= conditioned_q & (prompt_k | scene_k | (conditioned_k & causal))

    flow_block_id = positional_masks.get("flow_block_id")
    if bool(flow.any()):
        if flow_block_id is None:
            raise ValueError("dual Action/Scene Flow requires flow_block_id")
        same_flow_block = flow_block_id[:, :, None] == flow_block_id[:, None, :]
        visible |= flow_q & (prompt_k | (flow_k & same_flow_block))

    visible &= valid[:, :, None] & valid[:, None, :]
    return visible


def _dual_action_scene_flash_mask(moe_token_types, positional_masks):
    """Compact FlashMask bounds equivalent to dual-branch visibility."""
    direct = positional_masks["action_branch_positions"].bool()
    scene = positional_masks["scene_branch_positions"].bool()
    conditioned = positional_masks["conditioned_action_branch_positions"].bool()
    flow = moe_token_types.bool()
    batch_size, seq_len = direct.shape
    lts = torch.full(
        (batch_size, seq_len), seq_len, dtype=torch.int32, device=direct.device
    )
    ute = (
        torch.arange(seq_len, dtype=torch.int32, device=direct.device)
        .expand(batch_size, -1)
        .clone()
    )
    flow_block_id = positional_masks.get("flow_block_id")

    for row in range(batch_size):
        direct_pos = torch.where(direct[row])[0]
        scene_pos = torch.where(scene[row])[0]
        conditioned_pos = torch.where(conditioned[row])[0]
        flow_pos = torch.where(flow[row])[0]
        if direct_pos.numel():
            lts[row, direct_pos] = int(direct_pos[-1].item()) + 1
        if scene_pos.numel():
            scene_visible_end = (
                int(conditioned_pos[-1].item()) + 1
                if conditioned_pos.numel()
                else int(scene_pos[-1].item()) + 1
            )
            lts[row, scene_pos] = scene_visible_end
        if conditioned_pos.numel():
            lts[row, conditioned_pos] = int(conditioned_pos[-1].item()) + 1
        if flow_pos.numel():
            if flow_block_id is None:
                raise ValueError("dual Action/Scene Flow requires flow_block_id")
            block_ids = flow_block_id[row, flow_pos]
            if bool((block_ids < 0).any()):
                raise ValueError("every Flow token requires a non-negative block id")
            for block in torch.unique(block_ids).tolist():
                block_pos = torch.where(flow[row] & (flow_block_id[row] == int(block)))[
                    0
                ]
                start = int(block_pos[0].item())
                end = int(block_pos[-1].item()) + 1
                if end - start != int(block_pos.numel()):
                    raise ValueError("each Flow block must be contiguous")
                ute[row, block_pos] = start
                lts[row, block_pos] = end

    padding = positional_masks.get("padding_positions")
    if padding is not None:
        padding = padding.bool()
        lts[padding] = 0
        ute[padding] = seq_len
    valid_flow = positional_masks.get("valid_flow_action_positions")
    if valid_flow is not None:
        invalid_flow = flow & ~valid_flow.bool()
        lts[invalid_flow] = 0
        ute[invalid_flow] = seq_len
    return torch.stack((lts, ute), dim=-1).unsqueeze(1)


def _isolated_branch_flash_mask(moe_token_types, positional_masks):
    """Encode isolated branch visibility as FlashMask [LTS, UTE] bounds."""
    action = positional_masks["action_branch_positions"].bool()
    scene = positional_masks["scene_branch_positions"].bool()
    flow = moe_token_types.bool()
    # Validate disjointness and Flow metadata through the dense reference.
    # Use only its inexpensive shape/contract checks for normal operation.
    if action.shape != scene.shape or action.shape != flow.shape:
        raise ValueError("isolated branch masks must share [B,S] shape")
    if bool((action & scene | action & flow | scene & flow).any()):
        raise ValueError("Action, Scene, and Flow branch masks must be disjoint")

    batch_size, seq_len = action.shape
    device = action.device
    lts = torch.full((batch_size, seq_len), seq_len, dtype=torch.int32, device=device)
    ute = (
        torch.arange(seq_len, dtype=torch.int32, device=device)
        .expand(batch_size, -1)
        .clone()
    )
    flow_block_id = positional_masks.get("flow_block_id")

    for row in range(batch_size):
        action_pos = torch.where(action[row])[0]
        scene_pos = torch.where(scene[row])[0]
        if action_pos.numel():
            lts[row, action_pos] = int(action_pos[-1].item()) + 1
        if scene_pos.numel():
            lts[row, scene_pos] = int(scene_pos[-1].item()) + 1

        flow_pos = torch.where(flow[row])[0]
        if flow_pos.numel():
            if flow_block_id is None:
                raise ValueError(
                    "isolated branch Flow attention requires flow_block_id"
                )
            block_ids = flow_block_id[row, flow_pos]
            if bool((block_ids < 0).any()):
                raise ValueError("every Flow token requires a non-negative block id")
            for block in torch.unique(block_ids).tolist():
                block_pos = torch.where(flow[row] & (flow_block_id[row] == int(block)))[
                    0
                ]
                start = int(block_pos[0].item())
                end = int(block_pos[-1].item()) + 1
                if end - start != int(block_pos.numel()):
                    raise ValueError("each isolated Flow block must be contiguous")
                ute[row, block_pos] = start
                lts[row, block_pos] = end

    padding = positional_masks.get("padding_positions")
    if padding is not None:
        padding = padding.bool()
        lts[padding] = 0
        ute[padding] = seq_len
    valid_flow = positional_masks.get("valid_flow_action_positions")
    if valid_flow is not None:
        invalid_flow = flow & ~valid_flow.bool()
        lts[invalid_flow] = 0
        ute[invalid_flow] = seq_len
    return torch.stack((lts, ute), dim=-1).unsqueeze(1)


def _update_isolated_branch_position_ids(
    position_ids, moe_token_types, positional_masks
):
    """Reset Action/Scene/each Flow block to the same post-prompt anchor."""
    result = position_ids.clone()
    action = positional_masks["action_branch_positions"].bool()
    scene = positional_masks["scene_branch_positions"].bool()
    flow = moe_token_types.bool()
    flow_block_id = positional_masks.get("flow_block_id")

    for row in range(result.shape[1]):
        action_pos = torch.where(action[row])[0]
        scene_pos = torch.where(scene[row])[0]
        flow_pos = torch.where(flow[row])[0]
        candidates = [
            int(pos[0].item())
            for pos in (action_pos, scene_pos, flow_pos)
            if pos.numel()
        ]
        if not candidates:
            continue
        anchor_pos = min(candidates)
        anchor_ids = position_ids[:, row, anchor_pos]

        for branch_pos in (action_pos, scene_pos):
            if not branch_pos.numel():
                continue
            branch_start_ids = position_ids[:, row, int(branch_pos[0].item())]
            offset = branch_start_ids - anchor_ids
            result[:, row, branch_pos] = position_ids[
                :, row, branch_pos
            ] - offset.unsqueeze(-1)

        if flow_pos.numel():
            if flow_block_id is None:
                raise ValueError(
                    "isolated branch position reset requires flow_block_id"
                )
            block_ids = flow_block_id[row, flow_pos]
            for block in torch.unique(block_ids).tolist():
                block_pos = torch.where(flow[row] & (flow_block_id[row] == int(block)))[
                    0
                ]
                block_start_ids = position_ids[:, row, int(block_pos[0].item())]
                offset = block_start_ids - anchor_ids
                result[:, row, block_pos] = position_ids[
                    :, row, block_pos
                ] - offset.unsqueeze(-1)

    rtc_rope_gap = positional_masks.get("rtc_rope_gap", 0)
    if isinstance(rtc_rope_gap, torch.Tensor):
        rtc_rope_gap = rtc_rope_gap.item()
    rtc_rope_gap = int(rtc_rope_gap or 0)
    if rtc_rope_gap > 0 and "rtc_pinned" in positional_masks:
        suffix = flow & ~positional_masks["rtc_pinned"].bool()
        result = result + suffix.unsqueeze(0).to(result.dtype) * rtc_rope_gap
    return result


def _update_dual_action_scene_position_ids(
    position_ids, moe_token_types, positional_masks
):
    """Reset optional Direct AR and Scene+conditioned AR to one prompt anchor."""
    result = position_ids.clone()
    direct = positional_masks["action_branch_positions"].bool()
    scene = positional_masks["scene_branch_positions"].bool()
    conditioned = positional_masks["conditioned_action_branch_positions"].bool()
    flow = moe_token_types.bool()
    flow_block_id = positional_masks.get("flow_block_id")

    for row in range(result.shape[1]):
        direct_pos = torch.where(direct[row])[0]
        scene_pos = torch.where(scene[row])[0]
        conditioned_pos = torch.where(conditioned[row])[0]
        flow_pos = torch.where(flow[row])[0]
        candidates = [
            int(pos[0].item())
            for pos in (direct_pos, scene_pos, flow_pos)
            if pos.numel()
        ]
        if not candidates:
            continue
        anchor_ids = position_ids[:, row, min(candidates)]
        if direct_pos.numel():
            offset = position_ids[:, row, int(direct_pos[0].item())] - anchor_ids
            result[:, row, direct_pos] = position_ids[
                :, row, direct_pos
            ] - offset.unsqueeze(-1)
        scene_conditioned = torch.cat((scene_pos, conditioned_pos))
        if scene_conditioned.numel():
            offset = position_ids[:, row, int(scene_conditioned[0].item())] - anchor_ids
            result[:, row, scene_conditioned] = position_ids[
                :, row, scene_conditioned
            ] - offset.unsqueeze(-1)
        if flow_pos.numel():
            if flow_block_id is None:
                raise ValueError(
                    "dual Action/Scene position reset requires flow_block_id"
                )
            for block in torch.unique(flow_block_id[row, flow_pos]).tolist():
                block_pos = torch.where(flow[row] & (flow_block_id[row] == int(block)))[
                    0
                ]
                offset = position_ids[:, row, int(block_pos[0].item())] - anchor_ids
                result[:, row, block_pos] = position_ids[
                    :, row, block_pos
                ] - offset.unsqueeze(-1)
    return result


def update_position_ids(position_ids, moe_token_types, positional_masks):
    """Extracted from ActionModelMixMin._update_position_ids (was @staticmethod)."""
    if positional_masks is None:
        return position_ids

    if _has_dual_action_scene_layout(positional_masks):
        return _update_dual_action_scene_position_ids(
            position_ids, moe_token_types, positional_masks
        )
    if _has_isolated_branch_layout(positional_masks):
        return _update_isolated_branch_position_ids(
            position_ids, moe_token_types, positional_masks
        )

    if (
        _xcompute_update_position_ids is not None
        and torch.is_tensor(position_ids)
        and position_ids.is_cuda
        and torch.is_tensor(moe_token_types)
        and moe_token_types.is_cuda
    ):
        try:
            return _xcompute_update_position_ids(
                position_ids,
                moe_token_types,
                ar_predict_token_positions=positional_masks.get(
                    "ar_predict_token_positions"
                ),
                flow_block_id=positional_masks.get("flow_block_id"),
                rtc_pinned=positional_masks.get("rtc_pinned"),
                rtc_rope_gap=positional_masks.get("rtc_rope_gap", 0),
            )
        except Exception as exc:
            _handle_xcompute_attention_mask_error(exc)

    new_position_ids = position_ids.clone()
    flow_mask = moe_token_types == 1

    if "ar_predict_token_positions" in positional_masks:
        ar_predict_token_positions = positional_masks["ar_predict_token_positions"]

        start_ar_pos, end_ar_pos = find_first_last_ones(ar_predict_token_positions)
        start_flow_pos, _ = find_first_last_ones(flow_mask)

        for bs_i in range(position_ids.shape[1]):
            if start_ar_pos[bs_i] != -1 and end_ar_pos[bs_i] != -1:
                start_ar_ids = new_position_ids[:, bs_i, start_ar_pos[bs_i]]
                start_flow_ids = new_position_ids[:, bs_i, start_flow_pos[bs_i]]
                diff = start_flow_ids - start_ar_ids
                new_position_ids[:, bs_i, start_flow_pos[bs_i] :] = position_ids[
                    :, bs_i, start_flow_pos[bs_i] :
                ] - diff.unsqueeze(-1)

    # Parallel denoising samples share the first Flow block’s RoPE positions.
    # Apply any per-block delay adjustments after this reset.
    flow_block_id = positional_masks.get("flow_block_id")
    if flow_block_id is not None:
        for bs_i in range(new_position_ids.shape[1]):
            fb = flow_block_id[bs_i]
            if not bool((fb >= 0).any()):
                continue
            n_blocks = int(fb[fb >= 0].max().item()) + 1
            block0 = (fb == 0).nonzero(as_tuple=True)[0]
            for blk in range(1, n_blocks):
                blk_pos = (fb == blk).nonzero(as_tuple=True)[0]
                if blk_pos.numel() != block0.numel():
                    raise ValueError(
                        "flow_block_id requires equal-sized flow blocks for "
                        "position id reset: "
                        f"batch={bs_i}, block=0 has {block0.numel()} tokens, "
                        f"block={blk} has {blk_pos.numel()} tokens"
                    )
                new_position_ids[:, bs_i, blk_pos] = new_position_ids[:, bs_i, block0]

    rtc_rope_gap = positional_masks.get("rtc_rope_gap", 0)
    if isinstance(rtc_rope_gap, torch.Tensor):
        rtc_rope_gap = rtc_rope_gap.item()
    rtc_rope_gap = int(rtc_rope_gap or 0)
    if rtc_rope_gap > 0 and "rtc_pinned" in positional_masks:
        rtc_pinned = positional_masks["rtc_pinned"].bool()
        rtc_suffix_flow = flow_mask & ~rtc_pinned
        if rtc_suffix_flow.any():
            new_position_ids = new_position_ids + (
                rtc_suffix_flow.unsqueeze(0).to(new_position_ids.dtype) * rtc_rope_gap
            )

    return new_position_ids


def _apply_multisample_flow_blocks_flash(
    LTS, UTE, moe_token_types, flow_block_id, rtc_pinned=None
):
    """Restrict FlashMask visibility by dataset-provided flow block ids."""
    i32 = LTS.dtype
    B, S = LTS.shape
    flow_seq = moe_token_types == 1
    if not bool(flow_seq.any()):
        return

    valid_block = flow_seq & (flow_block_id >= 0)
    if not bool(valid_block.any()):
        return

    n_blocks = int(flow_block_id[valid_block].max().item()) + 1
    safe_block_id = torch.where(valid_block, flow_block_id, 0).long()
    pos = torch.arange(S, device=flow_block_id.device).expand(B, S)

    block_start = torch.full((B, n_blocks), S, dtype=torch.long, device=pos.device)
    block_end = torch.full((B, n_blocks), -1, dtype=torch.long, device=pos.device)
    block_start.scatter_reduce_(
        1,
        safe_block_id,
        torch.where(valid_block, pos, S),
        reduce="amin",
        include_self=True,
    )
    block_end.scatter_reduce_(
        1,
        safe_block_id,
        torch.where(valid_block, pos, -1),
        reduce="amax",
        include_self=True,
    )

    UTE[valid_block] = block_start.gather(1, safe_block_id)[valid_block].to(i32)
    LTS[valid_block] = (block_end.gather(1, safe_block_id)[valid_block] + 1).to(i32)

    if rtc_pinned is not None:
        pinned = rtc_pinned.bool() & valid_block
        suffix = valid_block & ~rtc_pinned.bool()
        suffix_start = torch.full((B, n_blocks), S, dtype=torch.long, device=pos.device)
        suffix_start.scatter_reduce_(
            1,
            safe_block_id,
            torch.where(suffix, pos, S),
            reduce="amin",
            include_self=True,
        )

        ones = torch.ones_like(safe_block_id, dtype=torch.long)
        pinned_counts = torch.zeros((B, n_blocks), dtype=torch.long, device=pos.device)
        suffix_counts = torch.zeros_like(pinned_counts)
        pinned_counts.scatter_add_(1, safe_block_id, torch.where(pinned, ones, 0))
        suffix_counts.scatter_add_(1, safe_block_id, torch.where(suffix, ones, 0))
        mixed_block = (pinned_counts > 0) & (suffix_counts > 0)
        suffix_in_mixed_block = suffix & mixed_block.gather(1, safe_block_id)
        UTE[suffix_in_mixed_block] = suffix_start.gather(1, safe_block_id)[
            suffix_in_mixed_block
        ].to(i32)


def _apply_multisample_flow_blocks_2d(attention_mask, flow_block_id, rtc_pinned=None):
    """Apply per-block flow attention and RTC asymmetric masking to dense masks."""
    flow_seq = flow_block_id >= 0
    if not bool(flow_seq.any()):
        return attention_mask

    zero = torch.zeros((), dtype=attention_mask.dtype, device=attention_mask.device)
    one = torch.ones((), dtype=attention_mask.dtype, device=attention_mask.device)

    flow_pairs = flow_seq[:, :, None] & flow_seq[:, None, :]
    attention_mask = torch.where(flow_pairs, zero, attention_mask)

    same_block_pairs = flow_pairs & (
        flow_block_id[:, :, None] == flow_block_id[:, None, :]
    )
    attention_mask = torch.where(same_block_pairs, one, attention_mask)

    if rtc_pinned is not None:
        pinned_query = rtc_pinned.bool()[:, :, None]
        suffix_key = ~rtc_pinned.bool()[:, None, :]
        pinned_to_suffix = same_block_pairs & pinned_query & suffix_key
        attention_mask = torch.where(pinned_to_suffix, zero, attention_mask)

    return attention_mask


def update_joint_attention_mask_2d(
    attention_mask,
    moe_token_types,
    positional_masks,
    causal_action_attention_mask=False,
):
    """Extracted from ActionModelMixMin._update_joint_attention_mask_2d.
    The only self attribute used was self.config.causal_action_attention_mask, now passed as parameter.
    """
    if attention_mask.dim() == 3:  # bs, seq_len, seq_len
        return attention_mask

    if _has_dual_action_scene_layout(positional_masks):
        visibility = _dual_action_scene_visibility(
            moe_token_types,
            positional_masks,
            attention_mask=attention_mask,
        )
        return visibility.to(dtype=torch.bfloat16)
    if _has_isolated_branch_layout(positional_masks):
        visibility = _isolated_branch_visibility(
            moe_token_types,
            positional_masks,
            attention_mask=attention_mask,
        )
        return visibility.to(dtype=torch.bfloat16)

    bs, seq_len = moe_token_types.shape[0], moe_token_types.shape[1]
    # Create a lower-triangular causal mask
    causal_mask = torch.tril(
        torch.ones(
            (seq_len, seq_len), dtype=torch.bfloat16, device=moe_token_types.device
        )
    )
    # Expand to the batch dimension
    attention_mask = causal_mask.unsqueeze(0).expand(bs, -1, -1)

    if positional_masks is not None and "padding_positions" in positional_masks:
        padding_positions = positional_masks["padding_positions"]
        # Set padding rows to zero
        attention_mask = torch.where(
            padding_positions[:, None, :],
            torch.zeros_like(attention_mask),
            attention_mask,
        )
        # Set padding columns to zero
        attention_mask = torch.where(
            padding_positions[:, :, None],
            torch.zeros_like(attention_mask),
            attention_mask,
        )

    # Set the moe1 region to 1 and mask it from the fast region
    moe1_mask = (moe_token_types[:, :, None]) & (moe_token_types[:, None, :])

    if (
        not causal_action_attention_mask
    ):  # If causal action attention mask is disabled, set the whole moe1 region to 1
        attention_mask = torch.where(
            moe1_mask, torch.ones_like(attention_mask), attention_mask
        )

    if (
        positional_masks is not None
        and "ar_predict_token_positions" in positional_masks
    ):
        ar_predict_token_positions = positional_masks["ar_predict_token_positions"]
        moe1_mask = (
            (moe_token_types[:, :, None]) & (ar_predict_token_positions[:, None, :])
        )
        attention_mask = torch.where(
            moe1_mask, torch.zeros_like(attention_mask), attention_mask
        )

    # AR and flow are bidirectional
    if positional_masks is not None and "ar_action_mask" in positional_masks:
        ar_action_mask = positional_masks["ar_action_mask"] != 0
        flow_positions = moe_token_types == 1
        if positional_masks.get("ar_visible", True):
            flow_ar_position = ar_action_mask | flow_positions
            flow_ar_mask = flow_ar_position[:, :, None] & flow_ar_position[:, None, :]
            attention_mask = torch.where(
                flow_ar_mask, torch.ones_like(attention_mask), attention_mask
            )
        else:
            flow_flow_mask = flow_positions[:, :, None] & flow_positions[:, None, :]
            ar_ar_mask = ar_action_mask[:, :, None] & ar_action_mask[:, None, :]
            flow_ar_mask = flow_flow_mask | ar_ar_mask

            affected = ar_action_mask | flow_positions  # (B, N)
            affected_pair = affected[:, :, None] & affected[:, None, :]
            attention_mask = attention_mask.masked_fill(affected_pair, 0)

            attention_mask = torch.where(
                flow_ar_mask, torch.ones_like(attention_mask), attention_mask
            )

    if positional_masks is not None and "flow_block_id" in positional_masks:
        rtc_pinned = positional_masks.get("rtc_pinned")
        attention_mask = _apply_multisample_flow_blocks_2d(
            attention_mask, positional_masks["flow_block_id"], rtc_pinned
        )

    if (
        positional_masks is not None
        and "valid_flow_action_positions" in positional_masks
    ):
        # true in moe_token_types but false in valid_flow_action_positions
        nonvalid_flow_action_positions = (
            moe_token_types & ~positional_masks["valid_flow_action_positions"]
        )
        attention_mask = torch.where(
            nonvalid_flow_action_positions[:, None, :],
            torch.zeros_like(attention_mask),
            attention_mask,
        )
        attention_mask = torch.where(
            nonvalid_flow_action_positions[:, :, None],
            torch.zeros_like(attention_mask),
            attention_mask,
        )

    return attention_mask


def update_joint_attention_flash_mask(
    attention_mask,
    moe_token_types,
    positional_masks,
    causal_action_attention_mask=False,
    debug=False,
    batch_size=None,
    seq_len=None,
    device=None,
):
    """Extracted from ActionModelMixMin._update_joint_attention_flash_mask.
    The only self attribute used was self.config.causal_action_attention_mask, now passed as parameter.
    """
    if _has_dual_action_scene_layout(positional_masks):
        if moe_token_types is None:
            raise ValueError("dual Action/Scene FlashMask requires moe_token_types")
        return _dual_action_scene_flash_mask(moe_token_types, positional_masks)
    if _has_isolated_branch_layout(positional_masks):
        if moe_token_types is None:
            raise ValueError("isolated branch FlashMask requires moe_token_types")
        return _isolated_branch_flash_mask(moe_token_types, positional_masks)

    if moe_token_types is None:
        if batch_size is None or seq_len is None:
            if attention_mask is None:
                raise ValueError(
                    "`batch_size` and `seq_len` are required when "
                    "`moe_token_types` and `attention_mask` are both None."
                )
            batch_size, seq_len = attention_mask.shape[:2]
        if device is None:
            if attention_mask is not None:
                device = attention_mask.device
            elif positional_masks:
                for value in positional_masks.values():
                    if hasattr(value, "device"):
                        device = value.device
                        break
                if device is None:
                    raise ValueError(
                        "`device` is required when `positional_masks` has no tensors."
                    )
            else:
                raise ValueError("`device` is required when `moe_token_types` is None.")
    else:
        device = moe_token_types.device
        batch_size, seq_len = moe_token_types.shape

    B, S = batch_size, seq_len
    i32 = torch.int32

    if (
        _xcompute_update_flash_mask is not None
        and moe_token_types is not None
        and torch.is_tensor(moe_token_types)
        and moe_token_types.is_cuda
    ):
        masks = positional_masks or {}
        try:
            return _xcompute_update_flash_mask(
                moe_token_types,
                padding_positions=masks.get("padding_positions"),
                ar_predict_token_positions=masks.get("ar_predict_token_positions"),
                valid_flow_action_positions=masks.get("valid_flow_action_positions"),
                ar_action_mask=masks.get("ar_action_mask"),
                flow_block_id=masks.get("flow_block_id"),
                rtc_pinned=masks.get("rtc_pinned"),
                causal_action_attention_mask=causal_action_attention_mask,
                ar_visible=masks.get("ar_visible", True),
            )
        except Exception as exc:
            _handle_xcompute_attention_mask_error(exc)

    # ---- Return-vector initialization ----
    LTS = torch.ones((B, S), device=device, dtype=i32) * S
    UTE = torch.arange(S, device=device, dtype=i32).unsqueeze(0).expand(B, S).clone()

    # Handle padding positions
    if positional_masks is not None and "padding_positions" in positional_masks:
        padding_positions = positional_masks["padding_positions"]
        LTS[padding_positions] = 0
        UTE[padding_positions] = S

    # Handle AR predict tokens
    if (
        positional_masks is not None
        and "ar_predict_token_positions" in positional_masks
    ):
        start_ar_pos, end_ar_pos = find_first_last_ones(
            positional_masks["ar_predict_token_positions"]
        )
        for bs_i in range(B):
            if end_ar_pos[bs_i] != -1:
                LTS[bs_i, positional_masks["ar_predict_token_positions"][bs_i]] = (
                    end_ar_pos[bs_i].to(i32) + 1
                )

    flow_mask = moe_token_types == 1 if moe_token_types is not None else None
    if positional_masks is None or "ar_action_mask" not in positional_masks:
        # Handle bidirectional flow action masks
        if flow_mask is not None and not causal_action_attention_mask:
            start_flow_pos, _ = find_first_last_ones(flow_mask)
            for bs_i in range(B):
                if start_flow_pos[bs_i] != -1:
                    UTE[bs_i, flow_mask[bs_i]] = start_flow_pos[bs_i].to(i32)
    else:
        # AR and flow are bidirectional
        ar_action_mask = positional_masks["ar_action_mask"] != 0
        if positional_masks.get("ar_visible", True):
            flow_ar_position = (
                ar_action_mask if flow_mask is None else ar_action_mask | flow_mask
            )
            for bs_i in range(B):
                idx = flow_ar_position[bs_i].nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    continue
                block_start = idx.min()
                block_end = idx.max() + 1
                # Set the visible range of every token in the block to [block_start, block_end)
                UTE[bs_i, idx] = block_start.to(i32)
                LTS[bs_i, idx] = block_end.to(i32)
        else:
            for bs_i in range(B):
                # 1) Flow sub-block: flow attends only to flow
                if flow_mask is not None:
                    flow_idx = flow_mask[bs_i].nonzero(as_tuple=True)[0]
                    if flow_idx.numel() > 0:
                        flow_start = flow_idx.min()
                        flow_end = flow_idx.max() + 1
                        # Only flow-token rows are set to [flow_start, flow_end)
                        UTE[bs_i, flow_idx] = flow_start.to(i32)
                        LTS[bs_i, flow_idx] = flow_end.to(i32)

                # 2) AR sub-block: AR attends only to AR
                ar_idx = ar_action_mask[bs_i].nonzero(as_tuple=True)[0]
                if ar_idx.numel() > 0:
                    ar_start = ar_idx.min()
                    ar_end = ar_idx.max() + 1
                    # Only AR-token rows are set to [ar_start, ar_end)
                    UTE[bs_i, ar_idx] = ar_start.to(i32)
                    LTS[bs_i, ar_idx] = ar_end.to(i32)

    if (
        positional_masks is not None
        and "flow_block_id" in positional_masks
        and flow_mask is not None
    ):
        _apply_multisample_flow_blocks_flash(
            LTS,
            UTE,
            moe_token_types,
            positional_masks["flow_block_id"],
            positional_masks.get("rtc_pinned"),
        )

    # Handle validation flow
    if (
        positional_masks is not None
        and "valid_flow_action_positions" in positional_masks
        and flow_mask is not None
    ):
        nonvalid_flow_action_positions = (
            flow_mask & ~positional_masks["valid_flow_action_positions"]
        )
        if nonvalid_flow_action_positions.any():
            LTS[nonvalid_flow_action_positions] = 0
            UTE[nonvalid_flow_action_positions] = S

    LTS = LTS.unsqueeze(-1)
    UTE = UTE.unsqueeze(-1)

    startend_row_indices = torch.cat([LTS, UTE], dim=-1)

    # add num_heads dimension
    startend_row_indices = startend_row_indices.unsqueeze(1)

    return startend_row_indices
