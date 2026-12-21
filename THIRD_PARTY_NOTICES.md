# Third-party notices

This repository includes adaptations of Wall-X and the Qwen3.5 model implementation by the Qwen and Hugging Face teams. The Apache License 2.0 text accompanying Wall-X is in `LICENSE`. Source files retain their upstream copyright headers. The adaptations include standalone weight loading, PyTorch operator selection, task adapters and training entry points.

The tokenizer requires Meta's VGGT-Omega package and its gated 1B 256 text checkpoint. Those files are separate downloads subject to the FAIR Noncommercial Research License.

- VGGT-Omega model access — https://huggingface.co/facebook/VGGT-Omega
- VGGT-Omega terms — https://github.com/facebookresearch/vggt-omega/blob/main/LICENSE
- FAST action vocabulary — https://huggingface.co/physical-intelligence/fast
- Qwen processor — https://huggingface.co/Qwen/Qwen3.5-2B
- DMuon — https://github.com/X-Square-Robot/dmuon

The Wall-OSS policies use a FAST vocabulary and Qwen processor assets. The native π₀.₅ policy adapts [OpenPI](https://github.com/Physical-Intelligence/openpi) and the Transformers implementations of Gemma, PaliGemma and SigLIP. Its base checkpoint and SentencePiece vocabulary are separate downloads. Each base model and vocabulary retains its own terms. The simulator interfaces adapt the Wall-X evaluation code including Harrix environment helpers. Simulation engines, benchmark assets and training datasets remain separate. The code license applies to source code. See each model’s license notice for the terms associated with its weights.
