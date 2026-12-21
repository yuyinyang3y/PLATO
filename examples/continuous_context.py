from images import parse
from plato import PLATOTokenizer
from plato.integration.context import ContinuousContext

args, images = parse()
tok = PLATOTokenizer.from_pretrained(args.checkpoint, device=args.device, decoder=False)
projector = ContinuousContext(hidden_size=2048).to(args.device)
embeddings = projector(tok.encode(images).pre_vq)
print("Current scene prefix for training", embeddings.shape)
