"""Use a fine-tuned pi0.5 directory on current RGB, language and robot state."""

from images import parse
from plato import Pi05Policy

args, images = parse(policy=True)
policy = Pi05Policy.from_pretrained(
    args.checkpoint, device=args.device, tokenizer=args.tokenizer
)
state = [float(n) for n in args.state.split(",")]
print(policy.predict_action(images, args.instruction, state))
