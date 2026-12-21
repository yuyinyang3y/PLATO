# LIBERO-Plus

Install LIBERO-Plus with its benchmark assets and a compatible robosuite environment. Install ImageMagick and the Python Wand package. The evaluation script loads MagickWand before importing PyTorch. Set `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl` for a headless NVIDIA host.

```bash
python scripts/evaluate_libero_plus.py --root /path/to/LIBERO-plus \
  --checkpoint ../release/PLATO-WallOSS-2B-LIBERO --suite all
```

Use `WallOSS-2B-Action-LIBERO` for the action-only control or `PLATO-WallOSS-2B-LIBERO-Context` with `--tokenizer ../release/PLATO-Tokenizer` for continuous current context. Add `--suite libero_spatial --task 0` for a single trial. Each selected instance has one trial. Shard tasks across independent processes with `--shard` and `--shards`. The seven perturbation categories are aggregated by summing counts across the four suites. The full evaluation comprises 10,030 trials.

Supply front and right-wrist images and a 7D right-arm state (position, axis-angle and gripper). The controller emits 10 × 7 native actions. The other 19 model dimensions are masked. Context uses the same observation as the RGB path and is evaluated once per chunk.

The original training run used a 20k schedule. The evaluated epoch label 10 corresponds to step 18,612. See `configs/libero/` for three recipes. The training code provides the camera/noise image-space augmentation proxy. It cannot synthesize the actual hidden surfaces revealed by simulator camera changes.

## Training and inference prompts

With one LeRobot task string, LIBERO Context training uses `Task: <task>`. Inference keeps the `Instruction: <task>` template used to evaluate the existing context checkpoint. The learned scene projection is a LayerNorm followed by a 16-to-2048 linear layer. A fresh Wall-OSS context run uses Xavier uniform weights with a dedicated seed of 10240 and a zero bias. Loading trained weights restores the saved projection.

## Action alignment

The three Wall-OSS recipes select the next ten action rows for an observation at t. Each episode of length L yields max(0, L−10) valid starts. The final observation never borrows an action from another episode. This selection matched the original processor on the reference LIBERO export. If your data already place the first prediction target in the current row, set `action_offset: 0` under `dataset` in your mapping. Check the gripper transition and the first motion before a full run. The π₀.₅ trainer keeps its own default offset of zero.
