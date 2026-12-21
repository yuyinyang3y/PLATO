"""Build controller statistics from training windows in the final action convention."""

import json
from pathlib import Path

import numpy as np


def state_bounds(root, spec):
    """Only xyz/gripper bounds are used for the tokenizer. Rotations are already bounded."""
    norm = spec.get("normalization", "dataset")
    if norm != "dataset":
        return [norm[k] for k in ("min", "max")]
    path = root / "meta/stats.json"
    if path.exists():
        stats = json.loads(path.read_text())[spec["key"]]
        keys = ("q01", "q99") if "q01" in stats and "q99" in stats else ("min", "max")
        bounds = [stats[k] for k in keys]
    elif (root / "meta/episodes_stats.jsonl").exists():
        with (root / "meta/episodes_stats.jsonl").open() as stream:
            data = [
                json.loads(line)["stats"][spec["key"]]
                for line in stream
                if line.strip()
            ]
        bounds = [
            np.min([r["min"] for r in data], axis=0),
            np.max([r["max"] for r in data], axis=0),
        ]
    else:
        raise ValueError(
            "Missing state statistics. Set state.normalization to explicit min and max, or disable dynamics."
        )
    return [
        np.asarray(a, np.float32).reshape(-1)[spec.get("indices", slice(None))]
        for a in bounds
    ]


def policy_stats(dataset, source):
    """Compute statistics on converted state/action vectors without decoding any RGB."""
    if source != "estimate":
        return json.loads(Path(source).read_text())
    # Evenly sample up to 128 episodes and 32 windows per episode.
    samples = []
    for i in np.linspace(
        0, len(dataset.episodes) - 1, min(128, len(dataset.episodes)), dtype=int
    ):
        ep = dataset.episodes[i]
        table = dataset._table(ep.path, vectors_only=True)
        count = dataset.window_count(ep)
        for start in np.linspace(0, count - 1, min(32, count), dtype=int):
            samples.append(
                dataset._vectors(
                    table, ep.start + int(start), episode_end=ep.start + ep.length
                )
            )
    dataset.tables.clear()
    name = {
        "libero": "libero_all",
        "robocasa": "robocasa",
        "robotwin": "robotwin_agilex",
    }[dataset.layout]
    width = {"libero": 7, "robocasa": 10, "robotwin": 20}[dataset.layout]
    offset = 10 if dataset.layout == "robocasa" else 0
    stats = {}
    states, actions = zip(*samples)
    for field, x in [("propri", np.stack(states)), ("action", np.concatenate(actions))]:
        if x.shape[1] != width:
            raise ValueError(f"Expected {width} active dimensions for {dataset.layout}")
        lo, hi = np.quantile(x, [0.001, 0.999], axis=0)
        constant = hi - lo < 1.0e-6
        lo[constant] -= 1.0
        hi[constant] += 1.0
        minimum, delta = -np.ones(26), 2 * np.ones(26)
        minimum[offset : offset + width] = lo
        delta[offset : offset + width] = hi - lo
        stats[f"normalizer_{field}.min.{name}"] = minimum.tolist()
        stats[f"normalizer_{field}.delta.{name}"] = delta.tolist()
    return stats
