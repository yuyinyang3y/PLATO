<h1 align="center">PLATO<br><sub>A Unified World-State Representation for VLA Perception and Prediction</sub></h1>

<p align="center"><strong>ICLR 2027</strong></p>

<p align="center">
  <strong>Yuyin Yang<sup>1,5</sup>, Zherui Qiu<sup>2,5</sup>, Junhao Cai<sup>5</sup>,
  Ran Yu<sup>5</sup>, Yihong Wu<sup>5</sup>, Can Zhao<sup>3,5</sup>,<br>
  Yulong Zhang<sup>4,5</sup>, Duo Han<sup>5</sup>, Tong Wang<sup>5</sup>,
  Qingwen Luo<sup>5</sup>, Ruyi Gan<sup>5,†</sup>, Hao Wang<sup>5,†</sup></strong>
</p>

<p align="center">
  <sup>1</sup>Fudan University &emsp;
  <sup>2</sup>University of Science and Technology of China &emsp;
  <sup>3</sup>Shanghai Jiao Tong University<br>
  <sup>4</sup>Peking University &emsp;
  <sup>5</sup>X Square Robot &emsp;
  <sup>†</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.34276"><b>Paper</b></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/yuyinyang3y/PLATO"><b>Hugging Face</b></a> &nbsp; · &nbsp;
  <a href="https://yuyinyang3y.github.io/PLATO/"><b>Website</b></a>
</p>

## 📑 Contents

- [Overview](#overview)
- [Installation](#installation)
- [Getting started](#getting-started)
- [VLA integration](#integration)
- [Training and evaluation](#training)
- [Results](#results)
- [Repository layout](#layout)
- [Citation and license](#citation)

<a id="overview"></a>

## 🔍 Overview

PLATO encodes one to three synchronized camera views into **128 world-state tokens**. The same frozen tokenizer gives a vision-language-action (VLA) policy context about the present and prediction targets for the future.

[![PLATO compresses multi-view RGB into world-state tokens. A policy uses current tokens as context and predicts future tokens during training.](docs/assets/plato-model.png)](docs/assets/plato-model.png)

| How PLATO is used | What the tokenizer provides | When it runs |
|---|---|---|
| **Current context** | 128 continuous pre-VQ features from the current observation | Training and inference |
| **Future supervision** | 128 discrete IDs from a later observation, used as prediction targets | Training only |
| **Both** | Current context for action prediction and a separate future prediction loss | Only current context at inference |

<a id="installation"></a>

## ⚙️ Installation

Use Python 3.10 or 3.11 with CUDA-enabled PyTorch. Run one of these commands from the repository root.

| Task | Install |
|---|---|
| Run the tokenizer or integrate it into your own VLA | `python -m pip install -e .` |
| Fine-tune or run π₀.₅ | `python -m pip install -e '.[pi05]'` |
| Train the tokenizer | `python -m pip install -e '.[train]'` |
| Train, run or evaluate Wall-OSS | `python -m pip install -e '.[train,vla,eval]'` |

To encode RGB with PLATO, [install VGGT-Omega](docs/installation.md) and point the loader to its [1B 256 text checkpoint](https://huggingface.co/facebook/VGGT-Omega).

```bash
export PLATO_VGGT=/path/to/vggt_omega_1b_256_text.pt
```

### Download checkpoints

All ten [checkpoints](docs/model_zoo.md) live in separate folders in [yuyinyang3y/PLATO on Hugging Face](https://huggingface.co/yuyinyang3y/PLATO). Sign in with an account that has access and download just the folders you need.

```bash
hf auth login
hf download yuyinyang3y/PLATO --include "PLATO-Tokenizer/*" --local-dir ../release
```

For the Wall-OSS example below, replace `PLATO-Tokenizer/*` with `PLATO-WallOSS-2B-LIBERO/*`. Pass the downloaded **checkpoint subdirectory** to the loader. The examples use `../release/` as the parent directory.

<a id="getting-started"></a>

## 🚀 Getting started

<a id="zero-shot"></a>

### Preview depth and geometry on your own images

Try the pretrained tokenizer **zero-shot** with a single RGB image. No dataset or labels are required.

```bash
python examples/reconstruct.py --checkpoint ../release/PLATO-Tokenizer \
  --head head.png --output outputs/scene.npz
```

Open **`outputs/scene.preview.png`** to see RGB, relative depth (yellow is near, purple is far), XYZ point maps and DINO features. The NPZ stores raw predictions and IDs. To include synchronized wrist views, add `--left-wrist left.png` or `--right-wrist right.png`, or both.

**Start with the frozen tokenizer.** Use the preview to check camera alignment and scene geometry. Evaluate the policy on held-out episodes before deciding whether to [train a tokenizer on your data](docs/tokenizer.md#optional-training-on-your-own-data).

<a id="pi05"></a>

### Fine-tune your own π₀.₅ checkpoint with PLATO

This release pairs **continuous context at t** with **discrete supervision at t+16**. The flower-insertion experiment in Section 4.2 of the paper used discrete current-scene context, which is outside the scope of this release.

To train the full policy, provide your OpenPI PyTorch checkpoint and a [LeRobot v2.1 or v3.0 dataset](docs/data_format.md). For multi-GPU training, [install DMuon](docs/installation.md#optional-policy-backends). **Set `CUDA_VISIBLE_DEVICES` to the GPUs allocated to your job.** The command launches up to eight visible GPUs.

```bash
python scripts/train_pi05.py \
  --pretrained /models/pi05_base_pytorch \
  --tokenizer ../release/PLATO-Tokenizer \
  --data-root /data/my_robot
```

The reference configuration uses eight GPUs, 16 samples per GPU, DMuon and SDPA. It saves every 5,000 steps in `outputs/pi05/<variant>/` and runs for 30,000 steps. Use a new `--output` directory for a second run of the same variant. Use `--max-steps 20000` to stop at the paper evaluation step. For a single-GPU check, expose one GPU and append `--accumulation 1 --workers 0 --max-steps 2 --weights-only`.

Check camera roles and action conventions. For LIBERO, add `--dataset configs/datasets/libero.yaml`. For fixed normalization, put the matching bounds in `meta/norm_stats.json` or use `--norm-stats`. The [π₀.₅ guide](docs/pi05.md) covers the text vocabulary, normalization, multi-GPU training and inference.

<a id="wall-oss"></a>

### Run a pretrained Wall-OSS policy

This LIBERO example predicts ten 7D actions from the current images, instruction and robot state.

```bash
python examples/infer_policy.py --checkpoint ../release/PLATO-WallOSS-2B-LIBERO \
  --head front.png --right-wrist wrist.png \
  --instruction "pick up the bowl" --state 0.3,0.1,0.2,0,0,0,0.02
```

This Wall-OSS checkpoint used PLATO supervision during 70k pretraining. LIBERO fine-tuning used action losses only, so this policy runs without the scene tokenizer. To use current context at inference, select `PLATO-WallOSS-2B-LIBERO-Context` and add `--tokenizer ../release/PLATO-Tokenizer`.

<a id="integration"></a>

## 🧩 Add PLATO to your own VLA

The bundled trainers handle encoding automatically. For a custom policy, take two frames from the same episode.

```python
from PIL import Image
from plato import PLATOTokenizer

tok = PLATOTokenizer.from_pretrained(
    "../release/PLATO-Tokenizer", device="cuda", decoder=False
)
current = tok.encode({"head": Image.open("current.png")})
context = current.pre_vq  # [1, 128, 16] before quantization

# Training only. Keep the future frame out of the action input.
future = tok.encode({"head": Image.open("future.png")})
targets = future.ids  # [1, 128] with IDs from 0 to 16,383
```

| Goal | Policy operation | Example |
|---|---|---|
| Continuous context | Project `current.pre_vq` to the policy embedding width | [Projection](examples/continuous_context.py) |
| Future supervision | Predict `future.ids` with a separate causal branch | [Scene loss](examples/future_supervision.py) |

[Attention masks and losses](docs/vla_integration.md) · [Tokenizer API and decoding](docs/tokenizer.md#encode-and-decode-in-python)

<a id="training"></a>

## 🛠️ Training and evaluation

| Goal | Guide | Output |
|---|---|---|
| Check a LeRobot dataset | [Field mapping and throughput](docs/data_format.md) | Validated windows, tensor shapes and read speed |
| Train a tokenizer on a new domain | [Stage 1 and Stage 2](docs/tokenizer.md#optional-training-on-your-own-data) | Continuous model followed by a quantized tokenizer |
| Compare π₀.₅ variants | [Four recipes](docs/pi05.md#recipes) | Baseline, context, supervision and joint policies |
| Fine-tune Wall-OSS | [Start from either 70k checkpoint](docs/pretraining.md#downstream-training) | Task-specific policies with matched controls |
| Evaluate a policy | [RoboTwin 2.0](docs/robotwin.md) · [RoboCasa](docs/robocasa.md) · [LIBERO-Plus](docs/libero.md) | Rollouts and success counts |

The [model zoo](docs/model_zoo.md) covers the final tokenizer, two 70k initializations and seven downstream policies. Training data, Stage 1 weights and real-robot policy weights are excluded. Exact reproduction also depends on the original data mixtures, normalization and training environment.

<a id="results"></a>

## 📊 Results

### PLATO supervision during pretraining

The table reports success rates for the **released Wall-OSS checkpoints**. Both models trained on actions for 70,000 steps. The PLATO variant also predicted future scene tokens during pretraining. Both variants then used action losses alone during downstream fine-tuning.

> **RoboTwin 2.0** · Both released policies use downstream training seed **10242** and evaluation seed **0**. Table 1(b) of the paper reports a different pair of runs. Its clean / randomized scores are 88.08% / 88.60% for action only and 89.72% / 89.18% with PLATO supervision. The RoboCasa and LIBERO-Plus scores below match Table 1(b).

| Benchmark | Action-only pretraining | Pretraining with PLATO supervision | Gain (percentage points) |
|---|---:|---:|---:|
| RoboTwin 2.0 · Clean / seen | 89.76% | **90.36%** | +0.60 |
| RoboTwin 2.0 · Randomized / unseen | 89.02% | **89.68%** | +0.66 |
| RoboTwin 2.0 · Combined | 89.39% | **90.02%** | +0.63 |
| RoboCasa Human-50 | 48.67% | **55.00%** | +6.33 |
| LIBERO-Plus | 81.25% | **88.82%** | +7.57 |

See the [success counts by task and perturbation](results/) and [checkpoint details](docs/model_zoo.md#compatibility).

### Continuous context during LIBERO fine-tuning

Starting from the same PLATO-supervised 70k checkpoint, we added **current continuous context** during LIBERO fine-tuning and inference. Overall success rose from 88.82% to **89.88%**, and camera-viewpoint success rose from 80.30% to **85.99%**.

<a id="layout"></a>

## 📂 Repository layout

| Directory | Contents |
|---|---|
| [`src/plato/tokenizer/`](src/plato/tokenizer/) | Multi-view encoder, quantizer, decoders and dynamics heads |
| [`src/plato/policies/`](src/plato/policies/) | π₀.₅ and Wall-OSS models, weight loading and action sampling |
| [`src/plato/integration/`](src/plato/integration/) | Context adapters, attention masks and scene supervision |
| [`src/plato/data/`](src/plato/data/) · [`configs/datasets/`](configs/datasets/) | LeRobot readers, transforms and robot mappings |
| [`src/plato/training/`](src/plato/training/) · [`configs/`](configs/) | Trainers, distributed backends and experiment recipes |
| [`scripts/`](scripts/) · [`examples/`](examples/) | Training, evaluation, visualization and inference commands |
| [`docs/`](docs/) · [`tests/`](tests/) | Detailed guides and regression tests |

<a id="citation"></a>

## 📄 Citation and license

If you use PLATO in your research, please cite our [ICLR 2027 paper](https://arxiv.org/pdf/2612.34276).

```bibtex
@inproceedings{yang2027plato,
  title = {{PLATO}: A Unified World-State Representation for {VLA} Perception and Prediction},
  author = {Yang, Yuyin and Qiu, Zherui and Cai, Junhao and Yu, Ran and Wu, Yihong and Zhao, Can and Zhang, Yulong and Han, Duo and Wang, Tong and Luo, Qingwen and Gan, Ruyi and Wang, Hao},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```

We thank the VGGT-Omega, OpenPI, Qwen and LeRobot teams for their work. See the [code license](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md) and individual model terms.
