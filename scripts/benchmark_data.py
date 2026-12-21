"""Check LeRobot column mapping and benchmark CPU loading without a model."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from plato.data.dataset import load_dataset
from plato.training.cli import batches, loader_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--dataset-factory")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--shuffle-block", type=int)
    parser.add_argument("--prefetch-factor", type=int)
    parser.add_argument("--in-order", action=argparse.BooleanOptionalAction)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=4)
    args = parser.parse_args()
    if (
        min(args.workers or 0, args.shuffle_block or 0, args.warmup) < 0
        or (args.prefetch_factor is not None and args.prefetch_factor < 1)
        or min(args.steps, args.batch_size) < 1
    ):
        parser.error("Invalid benchmark counts")
    cfg = yaml.safe_load(args.config.read_text())
    t0 = time.perf_counter()
    ds = load_dataset(
        args.data_root, args.dataset_factory, config=args.dataset, recipe=cfg
    )
    if hasattr(ds, "apply_recipe"):
        ds.apply_recipe(cfg)
    end = time.perf_counter()
    options = loader_options(args, cfg, hasattr(ds, "apply_recipe"))
    stream = batches(ds, cfg, 0, 1, args.batch_size, **options)
    timings = []
    samples = 0
    for i in range(args.warmup + args.steps):
        start = time.perf_counter()
        rows = next(stream)
        elapsed = time.perf_counter() - start
        if i == 0:
            first = elapsed
            print(
                "Example fields",
                {k: getattr(v, "shape", type(v).__name__) for k, v in rows[0].items()},
                flush=True,
            )
        if i >= args.warmup:
            samples += len(rows)
            timings.append(elapsed)
    print(
        json.dumps(
            dict(
                dataset=type(ds).__name__,
                windows=len(ds),
                **options,
                batch_size=args.batch_size,
                init_seconds=end - t0,
                first_batch_seconds=first,
                timed_samples=samples,
                windows_per_second=samples / sum(timings),
                median_batch_ms=1000 * np.median(timings),
                p95_batch_ms=1000 * np.percentile(timings, 95),
            )
        )
    )


if __name__ == "__main__":
    main()
