"""Action and scene teachers share a prefix. Neither is visible to Flow."""

import torch


def branch_masks(ids, action_bos, end, scene_bos, scene_end, flow, horizon):
    masks = {}
    labels = torch.full_like(ids, -100)
    for key, start_token, end_token in (
        ("action", action_bos, end),
        ("scene", scene_bos, scene_end),
    ):
        branch = torch.zeros_like(ids, dtype=torch.bool)
        targets = torch.zeros_like(branch)
        for row, seq in enumerate(ids):
            starts = (
                (seq == start_token).nonzero().flatten()
                if start_token is not None
                else []
            )
            if len(starts) == 0 and key == "scene":
                continue
            if len(starts) != 1:
                raise ValueError(f"Expected one {key} BOS")
            start = int(starts[0])
            stop = start + 1 + int((seq[start + 1 :] == end_token).nonzero()[0])
            end_exclusive = stop + 1
            if key == "action":
                # Preserve the post-EOS newline in the isolated branch. It carries no CE.
                boundary = seq.eq(flow)
                if scene_bos is not None:
                    boundary |= seq.eq(scene_bos)
                following = boundary[stop + 1 :].nonzero().flatten()
                if following.numel():
                    end_exclusive += int(following[0])
            branch[row, start:end_exclusive] = True
            targets[row, start + 1 : stop + 1] = True
        labels[targets] = ids[targets]
        masks[key + "_branch_positions"] = branch
        masks[("ar" if key == "action" else key) + "_loss_positions"] = targets
    is_flow = ids.eq(flow)
    masks["flow_block_id"] = torch.where(
        is_flow, (is_flow.long().cumsum(1) - 1) // horizon, -1
    )
    masks["ar_predict_token_positions"] = masks["action_branch_positions"]
    return labels, masks
