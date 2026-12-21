from images import parse
from plato import PLATOPolicy

args, images = parse(policy=True)
policy = PLATOPolicy.from_pretrained(
    args.checkpoint, device=args.device, tokenizer=args.tokenizer
)
state = [float(x) for x in args.state.split(",")]
actions = policy.predict_action(images, args.instruction, state)
print("Model actions", tuple(actions.shape), actions.cpu().numpy())
