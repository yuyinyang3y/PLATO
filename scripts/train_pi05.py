"""Train the full PyTorch pi0.5 with a PLATO tokenizer and local LeRobot dataset."""

import os
import sys
from pathlib import Path


def main():
    # A torchrun launch (including multi-node) already owns process placement.
    if not any(
        k in os.environ for k in ("WORLD_SIZE", "RANK", "LOCAL_RANK")
    ) and not any(arg in ("--help", "-h") for arg in sys.argv[1:]):
        import torch

        visible = torch.cuda.device_count()
        ranks = next(n for n in (8, 4, 2, 1) if n <= max(1, visible))
        if ranks > 1:
            print(f"Launching pi0.5 on {ranks} visible GPUs via torchrun", flush=True)
            os.execv(
                sys.executable,
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc-per-node={ranks}",
                    *sys.argv,
                ],
            )
        elif visible == 1:
            print(
                "Single GPU defaults to AdamW and batch 1. Use --accumulation 1 for a short smoke test.",
                flush=True,
            )
    from plato.training.cli import train

    if not any(x == "--config" or x.startswith("--config=") for x in sys.argv[1:]):
        default = (
            Path(__file__).resolve().parents[1]
            / "configs/pi05/continuous_context_supervision.yaml"
        )
        sys.argv.extend(("--config", str(default)))
    train("policy")


if __name__ == "__main__":
    main()
