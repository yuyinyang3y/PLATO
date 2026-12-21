"""Fit a shared number of Flow blocks into the pretraining sequence budget."""

import logging

import torch

logger = logging.getLogger(__name__)


def flow_count(lengths, horizon, budget, minimum, maximum):
    """Lengths include expanded image tokens and exactly one action block."""
    if not 1 <= minimum <= maximum or horizon < 1 or budget < 1:
        raise ValueError("Invalid Flow sample count or sequence budget")
    capacity = (budget - lengths) // horizon + 1
    keep = capacity >= minimum
    if not keep.any():
        raise ValueError(f"No samples fit {minimum} Flow blocks in {budget} tokens")
    return min(maximum, int(capacity[keep].min())), keep


def expand_flow(data, *, horizon, budget, minimum, maximum, action_id, pad_id, views):
    """Expand right-padded action suffixes and select the matching packed images."""
    ids = data["input_ids"]
    mask = data["attention_mask"]
    lengths = mask.long().sum(dim=1)
    count, keep = flow_count(lengths, horizon, budget, minimum, maximum)
    selected = keep.nonzero(as_tuple=True)[0]
    if not keep.all():
        logger.warning(
            "Dropped %d/%d samples over the %d-token budget",
            len(keep) - len(selected),
            len(keep),
            budget,
        )
        grid = data["image_grid_thw"].reshape(len(keep), views, 3)
        patches = grid.prod(-1).sum(-1).tolist()
        packed = data["pixel_values"].split(patches)
        data["pixel_values"] = torch.cat([packed[i] for i in selected.tolist()])
        data["image_grid_thw"] = grid[keep].reshape(-1, 3)
        ids, mask, lengths = ids[keep], mask[keep], lengths[keep]
    prefix = lengths - horizon
    if (prefix < 0).any() or not torch.all(ids.eq(action_id).sum(1) == horizon):
        raise ValueError("Expected exactly one complete action block per sample")
    pos = torch.arange(ids.shape[1], device=ids.device)
    if not torch.equal(
        ids.eq(action_id), (pos >= prefix[:, None]) & (pos < lengths[:, None])
    ):
        raise ValueError("Expected a right-padded action suffix")
    final_lengths = prefix + horizon * count
    final_length = int(final_lengths.max())
    positions = torch.arange(final_length, device=ids.device)
    valid = positions < final_lengths[:, None]
    # Trim any padding left over after dropping overlong samples.
    expanded = ids.new_full((len(ids), final_length), pad_id)
    width = min(ids.shape[1], final_length)
    expanded[:, :width] = ids[:, :width]
    expanded.masked_fill_(positions >= prefix[:, None], action_id)
    expanded.masked_fill_(~valid, pad_id)
    data["input_ids"] = expanded
    data["attention_mask"] = valid.to(mask.dtype)
    return count, selected
