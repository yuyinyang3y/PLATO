"""PLATO teacher forcing for prefix-LM policies such as pi0.5."""

import torch
from torch import nn
import torch.nn.functional as F


def prefix_mask(valid, length):
    b, n = valid.shape
    keys = F.pad(valid.bool(), (0, length), value=True)
    causal = torch.ones(
        n + length, n + length, device=valid.device, dtype=torch.bool
    ).tril()
    causal[:n, :n] = True
    return causal[None] & keys[:, None, :] & keys[:, :, None]


class SceneSupervision(nn.Module):
    """IDs 0/1 are BOS/EOS. Raw code IDs are shifted by two."""

    def __init__(self, hidden_size, codebook_size=16384):
        super().__init__()
        self.embedding = nn.Embedding(codebook_size + 2, hidden_size)
        self.lm_head = nn.Linear(hidden_size, codebook_size + 2, bias=False)
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    def loss(self, vlm, prefix, valid, target_ids):
        ids = F.pad(target_ids.long() + 2, (1, 0))
        ids = F.pad(ids, (0, 1), value=1)
        teacher = self.embedding(ids) * prefix.shape[-1] ** 0.5
        inputs = torch.cat([prefix, teacher.to(prefix)], 1)
        mask = prefix_mask(valid, ids.shape[1])
        pos = F.pad(valid.long(), (0, ids.shape[1]), value=1).cumsum(-1) - 1
        hidden = vlm(inputs, mask, pos)[:, prefix.shape[1] : -1]
        logits = self.lm_head(hidden.to(self.lm_head.weight))
        return F.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:])
