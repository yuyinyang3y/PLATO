# VLA integration

## Future-state supervision

Freeze the encoder and use clean future RGB at the configured offset. A single scene yields 128 discrete codes. Wall-OSS converts them to the language vocabulary. The physical sequence contains a prompt, an action branch, a scene branch and one or more Flow blocks. The two autoregressive branches attend to the prompt and their own causal history. Each Flow block sees the prompt and its own block. Positions reset at the branch boundary. Both the dense attention and recurrent pathways must preserve isolation.

`integration/attention_mask.py` constructs target positions. The original training convention includes the terminal token after the 128 code targets. The policy preserves separate mean reductions for action and scene CE. At deployment, omit all future inputs and teacher branches.

## Current observations

A continuous prefix uses a learned LayerNorm over 16 channels and a linear projection to width 2048. These 128 positions carry no scene labels or separators. Current context stays visible to the action branches. Tokenizer codebook vectors remain frozen.

`examples/continuous_context.py` and `examples/future_supervision.py` illustrate individual operations. Newly initialized adapters require training. The LIBERO context checkpoint includes trained projection weights.

## Full π₀.₅ training

Use [the native trainer](pi05.md) for the OpenPI PyTorch architecture. It supports continuous current context, discrete future supervision and their combination. The trainer computes the scene loss using a separate Scene prompt. Flow receives only the current observation and context.

## Optional Python host

`Pi05PLATO` accepts a PyTorch host and a frozen tokenizer. Implement `prepare_window(row, device)`, `embed_observation(batch)`, `flow_loss(obs, prefix, valid)`, `run_prefix_lm(embeddings, visible, positions)` and `sample_actions(obs, prefix, valid)`. Input windows contain current and future RGB at offset 16. Pass only the current observation to the action path. The prefix-LM call receives a boolean visibility matrix where True permits attention. Scene BOS and EOS are 0 and 1. Codes start at 2. The scene objective has weight 0.01.

```bash
python examples/pi05_joint_training.py
python scripts/train_policy.py --config configs/pi05/continuous_context_supervision.yaml \
  --host your_package:make_host --pretrained /path/to/pi05 \
  --tokenizer ../release/PLATO-Tokenizer --dataset configs/datasets/custom_single_arm.yaml \
  --data-root /data/my_robot --output outputs/pi05
```

The first command is a synthetic interface test. The host adapter is intended for custom architectures. Implement `prepare_batch(rows, device)` for non-tensor data or custom padding. Otherwise per-window results are concatenated on their batch dimension. The second requires your host and pi0.5 assets. See the PaliGemma host adapter for a reference implementation. No physical robot deployment is invoked.

The concrete host interface is implemented by `plato.policies.pi05.paligemma.PaliGemmaHost`. Construct it with a compatible PyTorch policy and a preprocessing function. That function should return a batch with `vision` and `image_masks` for the vision tower, `language_ids`, `language_mask`, `state`, normalized `actions` and an optional `action_mask`. Add named RGB mappings `images` and `future_images` for PLATO. The sample method denoises a normalized action chunk using the same prefix on each Euler step. Apply the host robot's inverse normalization before interpreting actions.
