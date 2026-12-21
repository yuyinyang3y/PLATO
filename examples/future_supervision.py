"""Pass future images with --head and optional wrist views."""

import torch
from images import parse
from plato import PLATOTokenizer
from plato.integration.supervision import SceneSupervision

args, images = parse()
tok = PLATOTokenizer.from_pretrained(args.checkpoint, device=args.device, decoder=False)
future = tok.encode(images).ids
head = SceneSupervision(hidden_size=128).to(args.device)
# A small stand-in for the current VLM prefix and masked language transformer.
prefix = torch.randn(1, 16, 128, device=args.device, requires_grad=True)
valid = torch.ones(1, 16, device=args.device, dtype=torch.bool)


def vlm(x, visible, positions):
    return torch.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=visible)


loss = head.loss(vlm, prefix, valid, future)
loss.backward()
print("Scene CE", loss.item(), "prefix gradient", prefix.grad.norm().item())
