"""Aggregate completed trials by model, setting and task or perturbation category."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(root):
    counts = defaultdict(lambda: [0, 0])
    seen = set()
    for p in root.rglob("*.jsonl"):
        for row in map(json.loads, p.read_text().splitlines()):
            run = row.get("run_id", "legacy")
            key = (run,) + tuple(
                row[k] for k in ("model", "seed", "setting", "task", "episode")
            )
            if key in seen:
                raise ValueError(f"Repeated trial {key}")
            seen.add(key)
            for group in (row.get("category", row["task"]), row["setting"], "overall"):
                c = counts[(row["model"], row["seed"], run, group)]
                c[0] += int(row["success"])
                c[1] += 1
    for (model, seed, run, group), (n, m) in sorted(counts.items()):
        print(model, seed, run[:16], group, f"{n}/{m}", f"{100 * n / m:.2f}%")
    if not counts:
        raise ValueError("No completed trials")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root)
