from images import parse
from plato import PLATOTokenizer

args, images = parse()
tokenizer = PLATOTokenizer.from_pretrained(
    args.checkpoint, device=args.device, decoder=False
)
out = tokenizer.encode(images)
print("Scene IDs", out.ids.tolist())
print("Pre-VQ", tuple(out.pre_vq.shape), "pre-MLP", tuple(out.features.shape))
