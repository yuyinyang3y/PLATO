# Installation

Use Python 3.10 or 3.11. Install a compatible CUDA build of PyTorch before the package. The tested software stack includes PyTorch 2.11.0+cu128, torchvision 0.26.0, Transformers 5.2.0, tokenizers 0.22.2, accelerate 1.14.0 and vector-quantize-pytorch 1.30.1 on Linux. Use separate simulator environments when their MuJoCo or robosuite versions conflict.

```bash
python -m pip install -e '.[vla,pi05,train,eval,test]'
python -m pytest -q
```

The training extra includes PyArrow and PyAV to read LeRobot data directly. Datasets and weights remain separate from the package.

For tokenizer training, encoding and continuous context, install VGGT-Omega from a compatible checkout. The tested revision is `39a0cb8af88554f15ddcb5354cd52bde588fa014`. The upstream package declares NumPy <2. Isolate it from simulation packages that need a different NumPy version.

```bash
python -m pip install -e /path/to/vggt-omega
export PLATO_VGGT=/path/to/vggt_omega_1b_256_text.pt
```

Obtain the backbone via https://huggingface.co/facebook/VGGT-Omega. If no path is specified, the loader uses the Hub client and the current user's access. Set `HF_HUB_OFFLINE=1` and provide local paths for offline operation. No private dataset or custom CUDA extension is required by the public loaders. Optional flash-linear-attention and causal-conv1d speed up the gated delta layers. The policy evaluation guides target CUDA.

Distributed policy training uses the public DMuon package with FSDP2. Install a compatible DMuon checkout in that environment. Use `--optimizer adamw` to select the simpler DDP reference path explicitly. Training and evaluation commands in these guides run from the repository root.


## Optional policy backends

The π₀.₅ launcher uses DMuon with the pure backend on multiple GPUs and AdamW on a single GPU. Both use PyTorch SDPA. Install the `pi05` extra and the VGGT-Omega package above for PLATO training. The first use may fetch the PaliGemma SentencePiece vocabulary. See [offline setup](pi05.md).

For multi-GPU policy training, use a compatible [DMuon](https://github.com/X-Square-Robot/dmuon) checkout. The tested checkout was `f123102`. Install it with `python -m pip install -e /path/to/dmuon` after checking out that revision. The implementation uses the dedicated parameter hooks, optimizer state APIs and gradient clipping available in that revision.

The opt-in flags `--attention flash_mask` and `--xcompute` require separately built CUDA extensions matching the installed PyTorch and CUDA runtime. The tested FlashMask interface was `flash_mask.flash_mask_interface.flash_mask_attn_func` with native grouped-query backward, revision `f3a8cd5`. The tested XCompute implementation was revision `acf2cd4`. These extensions and compiled binaries are separate from this package. If those builds are unavailable, use SDPA and omit `--xcompute`. For a FlashMask build that requires equal head counts set `PLATO_FLASH_NATIVE_GQA=0` to expand keys and values.

```bash
python -c "import dmuon, xcompute; from flash_mask.flash_mask_interface import flash_mask_attn_func"
```
