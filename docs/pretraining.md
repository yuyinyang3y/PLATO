# Training Wall-OSS

**You can train a VLA with the released tokenizer as-is.** Start with the zero-shot reconstruction check in `docs/tokenizer.md`. For PLATO supervision or current context, pass `--tokenizer ../release/PLATO-Tokenizer` and keep the encoder frozen. Train your own tokenizer only if the pretrained representation remains inadequate on your target scenes after checking the inputs. Action-only training needs no tokenizer.

## Continue from a 70k checkpoint

Both 70k checkpoints use a Qwen3.5-2B language backbone, an action expert, AR coefficient 1 and Flow coefficient 10. The PLATO run adds future scene cross-entropy with coefficient 0.1 and offset 32. The example below **continues training** from the PLATO 70k checkpoint on your own data. With eight ranks it uses a global batch of 144.

The paper’s Table 11 describes the original 70k comparison. Both runs started from the same earlier Wall-OSS checkpoint and used 24 GPUs with a global batch of 432. The initial checkpoint and the original training mixture are outside this release.

```bash
torchrun --standalone --nproc_per_node=8 scripts/train_policy.py \
  --config configs/pretrain/plato_supervision.yaml \
  --pretrained ../release/PLATO-WallOSS-2B-70K \
  --tokenizer ../release/PLATO-Tokenizer \
  --dataset configs/datasets/pretrain.yaml --data-root /data/pretraining \
  --output outputs/continued
```

For the action-only objective use `configs/pretrain/action_only.yaml`, `WallOSS-2B-Action-70K` and omit `--tokenizer`. For a new controlled comparison, match the starting weights, processor, dataset and sample order.

## Pretraining sequence lengths

The two 70k recipes fit a common count of Flow samples into each rank’s batch. The budget is 781 tokens for action only and 911 with future supervision. After image expansion, count the tokens with a single Flow block, then add as many complete blocks as fit. Each retained row needs at least two blocks and can use up to ten. The longest eligible row determines the count for that batch. Overlong samples and their corresponding images, actions and masks are dropped together. An entirely overlong batch raises an error. The configured fallback is eight. For fixed sampling, disable `adaptive_num_flow_samples.enabled` and set `flow_samples` explicitly.

The downstream recipes use fixed counts. A fresh RoboTwin run resets the scene vocabulary using seed 10242 for both 70k initializations. The FAST rows remain intact for the PLATO base. The LIBERO and RoboCasa PLATO recipes retain the learned scene rows. A resumed optimization restores the saved parameters. The original multi-source dataset and per-robot sampling rules remain external.

## A custom robot with LeRobot

Check the source fields and choose a controller convention in `configs/datasets/`. For example, a dual-arm dataset with absolute EEF targets can use the supplied dual-arm mapping with future supervision.

```bash
python scripts/train_policy.py --config configs/walloss/supervision.yaml \
  --dataset configs/datasets/custom_dual_arm.yaml --data-root /data/my_robot \
  --pretrained ../release/WallOSS-2B-Action-70K \
  --tokenizer ../release/PLATO-Tokenizer --output outputs/my_robot
```

Use `configs/walloss/action_only.yaml` and omit `--tokenizer` for a control. These custom recipes require `policy_layout`. Use `action_horizon` and `future_offset` in the dataset mapping to override the default 32-step settings. Confirm the field order and units before training. The 26D pretraining mapping expects already prepared Wall-OSS commands and matched statistics.

## FAST action encoding

Flow retains the 26-dimensional action layout and per-sample DOF mask. FAST encodes the active columns of each normalized action chunk, in order. The default active columns are 0–19 for RoboTwin, 10–19 for RoboCasa and 0–6 for LIBERO. For a custom padded window, supply a 26-element `mask` when the default layout differs from the active joints. Never infer validity from whether the action value is zero.

If continuing an older training run, check the FAST targets and [RoboTwin window settings](robotwin.md#training-windows). These affect the loss scale and effective sample count. For controlled comparisons, start both runs from the same initialization and use the same input conventions throughout.

## Downstream training

```bash
torchrun --standalone --nproc_per_node=8 scripts/train_policy.py \
  --config configs/robocasa/plato.yaml \
  --pretrained ../release/PLATO-WallOSS-2B-70K \
  --dataset configs/datasets/robocasa.yaml --data-root /data/robocasa \
  --output outputs/robocasa
```

Use `action_only.yaml` with `WallOSS-2B-Action-70K` or `plato.yaml` with `PLATO-WallOSS-2B-70K`. Both downstream variants train only action losses. The name identifies the source of initialization. LIBERO also has `plato_context.yaml` using the PLATO base and `--tokenizer ../release/PLATO-Tokenizer`.

To train a LIBERO policy with the frozen pretrained tokenizer as current context, run

```bash
python scripts/train_policy.py --config configs/libero/plato_context.yaml \
  --dataset configs/datasets/libero.yaml --data-root /data/libero \
  --pretrained ../release/PLATO-WallOSS-2B-70K \
  --tokenizer ../release/PLATO-Tokenizer --output outputs/libero-context
```

Downstream training starts a fresh step counter and optimizer. The saved base task definition is replaced with the benchmark task and statistics. The full action baseline requires expanding 250132 embedding rows to 266519 with the historical Scene initialization rule. Keep the processor paired with the corresponding model.

The LIBERO checkpoints used for evaluation were saved at step 18,612 of the 20k schedule. The supplied recipes stop at that checkpoint.

| Task | Training seed | Sampler seed | Ranks | Per rank | Accumulation | Checkpoint step | Cosine length | Flow samples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RoboTwin | 10242 | 10237 | 16 | 9 | 2 | 100000 | 200000 | 10 |
| RoboCasa | 10240 | 10240 | 8 | 9 | 2 | 20000 | 60000 | 8 |
| LIBERO | 10240 | 10240 | 8 | 9 | 2 | 18612 | 20000 | 10 |

Use normal torchrun rendezvous arguments for multiple nodes. Each rank packs the local batch into one model forward and backward, including right padding for text and branch masks. Gradient accumulation operates across batches. The frozen scene encoder can split images into smaller chunks. Use `--optimizer dmuon --dmuon-backend fsdp2 --attention flash_mask --xcompute` with compatible extensions. See [installation](installation.md). A single-rank development run uses AdamW. Distributed policy jobs use DMuon by default. A reduced run can override `--batch-size 1 --accumulation 1 --max-steps 1`. Training checkpoints include optimizer state and can be large. The loader checks the saved recipe on resume. Recovery checkpoints store the per-rank sampler cursor. Keep the dataset order, batch size, rank count and shuffle configuration unchanged. Augmentation randomness and worker completion order can still differ.

Saved step directories use the same inference loader as the published checkpoints. The separate recovery file contains optimizer state and is only needed for resuming training.
