# Tokenizer

## Start with zero-shot reconstruction

Use the released `PLATO-Tokenizer` checkpoint directly on representative RGB frames. You can skip Stage 1 and Stage 2 when the frozen tokenizer works for your task. No robotics dataset or policy checkpoint is needed for this check.

The frozen VGGT-Omega backbone exposes 24 layers. The student reads those layers with 128 queries of width 1024, contextualizes them, projects to width 16 and quantizes using cosine similarity and a 16,384-entry EMA codebook.

| Field | Shape | Meaning |
|---|---|---|
| ids | B × 128 | Integer code indices starting at zero |
| pre_vq | B × 128 × 16 | Continuous representation used for current context in π₀.₅ and LIBERO |
| features | B × 128 × 1024 | Contextualized features before the bottleneck projection |
| recovered | B × 128 × 1024 | Reconstructed latent slots when the decoder is loaded |

Use `estimate_pose=True` to obtain predicted camera conditioning when a head camera is present. The default uses a learned null-pose embedding. Pass the returned image shape when decoding rectangular images. Balanced resizing targets 256-pixel scale with dimensions divisible by 16. Depth, point maps and DINO targets are teacher estimates.

```bash
python examples/reconstruct.py --checkpoint ../release/PLATO-Tokenizer \
  --head head.png --output outputs/scene.npz

python examples/reconstruct.py --checkpoint ../release/PLATO-Tokenizer \
  --head head.png --left-wrist left.png --right-wrist right.png --output outputs/multiview.npz
```

Open `outputs/scene.preview.png` or `outputs/multiview.preview.png` to compare the input RGB, depth, XYZ point map and DINO features. The preview clips each display channel to the scene's 2nd and 98th percentiles. Views share one PCA basis for DINO. Colors can change between runs on different scenes. Depth is relative and the visualization does not establish metric accuracy.

The compressed archive stores the view names in `views`, code indices in `ids`, and the unscaled decoder outputs in `depth`, `pointmap` and `dino`. Each view also gets a separately scaled grayscale depth image, such as `outputs/scene.head.png`.

## Encode and decode in Python

To inspect the IDs and feature shapes for one frame, run

```bash
python examples/encode.py --checkpoint ../release/PLATO-Tokenizer --head head.png
```

To reconstruct the scene in Python, pass the camera conditioning and image shape from the same observation to the decoder.

```python
from PIL import Image
from plato import PLATOTokenizer

tok = PLATOTokenizer.from_pretrained("../release/PLATO-Tokenizer", device="cuda")
scene = tok.encode({"head": Image.open("head.png")}, estimate_pose=True)
print(scene.ids.shape, scene.pre_vq.shape)
geometry = tok.decode(scene.ids, scene.cameras, scene.image_shape)
print(geometry.depth.shape, geometry.pointmap.shape, geometry.dino.shape)
```

Use `decoder=False` to skip reconstruction weights when you only need codes or features. The token count stays at 128 for one, two or three views.

## Optional training on your own data

First check camera role assignments, synchronized frames and RGB preprocessing. Consider training a new tokenizer only if zero-shot results remain inadequate for the target task. Compare the frozen and newly trained representations on held-out episodes. Keep existing policy checkpoints paired with their original tokenizer.

If you choose to train, follow `docs/data_format.md` and run both stages. The published final tokenizer is ready for inference. Stage 2 training requires the continuous checkpoint produced by Stage 1.

```bash
torchrun --standalone --nproc_per_node=8 scripts/train_tokenizer.py \
  --config configs/tokenizer/stage1.yaml --dataset configs/datasets/libero.yaml \
  --data-root /data/libero --output outputs/continuous
torchrun --standalone --nproc_per_node=8 scripts/train_tokenizer.py \
  --config configs/tokenizer/stage2.yaml --dataset configs/datasets/libero.yaml \
  --data-root /data/libero \
  --init-from outputs/continuous/step_00034000/stage1.safetensors --output outputs/discrete
```

Stage 1 trains continuous reconstruction on current observations with 18 windows per GPU. Stage 2 uses 12 per GPU. Reduce `--batch-size` for smaller devices and check your effective batch size. Stage 2 starts from those weights and initializes the codebook with current and future projections from 32 batches. The student unfreezes at step 1000. Clean-target consistency ramps up through step 5000. Dynamics weights rise to 0.05 each between steps 2000 and 4000. Both frames supervise geometry and semantics. Stage 2 also uses EMA loss balancing, commitment, codebook diversity and input perturbation.

For RGB-only training use `configs/datasets/rgb.yaml` or set `dynamics: false` in your mapping. The two stages are continuous reconstruction and joint quantization. Stage 2 starts directly from `stage1.safetensors`. An existing compatible continuous checkpoint can also be supplied by its original filename.

The historical run switched data mixtures after step 14000. The included recipe uses the dataset you provide throughout. A model trained on different data should be evaluated separately. Use `--resume outputs/discrete/resume.pt` with the same config and Stage 1 source to restore model, optimizer and step. New recovery files restore per-rank sampler progress. Older files without sampler state restart the data iterator. Local recovery files are private training artifacts.

## Stage 2 loss scaling

For each of the current and future frames, the quantizer computes a commitment MSE on normalized features and a diversity penalty. For diversity, it averages the soft assignment probabilities across the local batch separately at each of the 128 positions, computes negative entropy at each position, then averages those values over positions. The softmax uses cosine similarities multiplied by 10.

The two coefficients in the quantizer configuration are **internal** weights. The trainer sums the two frame losses and multiplies the result by 0.1. For each frame, the contribution is `0.1 × (0.25 × commitment + 0.01 × diversity)`. This gives effective weights of 0.025 and 0.001, respectively.

The reconstruction terms share the same scale after normalization by their individual moving averages. For the first 1,000 steps, a latent alignment loss also anchors the quantized representation to the frozen continuous encoder.
