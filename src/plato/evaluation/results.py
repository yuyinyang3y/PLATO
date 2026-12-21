"""Keep evaluation results bound to the exact inference inputs."""

import hashlib
import json
import os
from tempfile import NamedTemporaryFile


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluation_run(policy, benchmark, args, root):
    base = policy.path
    index = base / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values())
    files = {
        name: base / name
        for name in (
            "config.json",
            "normalization.json",
            "policy_config.json",
            index.name,
            *sorted(shards),
        )
    }
    for path in (base / "processor").rglob("*"):
        if path.is_file():
            files[path.relative_to(base).as_posix()] = path
    if policy.info.get("context"):
        files.update(policy.tokenizer.encoding_files)

    # Hash actual bytes, including locally exported weights without a release manifest.
    # Task subsets and shard indices intentionally share this namespace.
    manifest = {
        "protocol": 1,
        "benchmark": benchmark,
        "model": policy.info["name"],
        "step": policy.info.get("step"),
        "seed": args.seed,
        "episodes": args.episodes,
        "simulator": hashlib.sha256(str(root).encode()).hexdigest() if root else None,
        "files": {name: file_digest(path) for name, path in files.items()},
    }
    payload = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    run_id = hashlib.sha256(payload.encode()).hexdigest()
    output = (args.output / f"{base.name}-{run_id[:16]}" / f"seed{args.seed}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    dest = output / "run.json"
    if not dest.exists():
        # Publish a complete file even if several shards start simultaneously.
        with NamedTemporaryFile(mode="w", dir=output, delete=False) as f:
            f.write(payload)
        os.replace(f.name, dest)
    if dest.read_text() != payload:
        raise ValueError(f"Evaluation manifest mismatch in {output}")
    return output, run_id


def completed_trials(path, *, run_id, model, seed, setting, task, episodes):
    done = {}
    if not path.exists():
        return done
    expected = {
        "run_id": run_id,
        "model": model,
        "seed": seed,
        "setting": setting,
        "task": task,
    }
    for row in map(json.loads, path.read_text().splitlines()):
        i = row.get("episode")
        if (
            any(row.get(k) != v for k, v in expected.items())
            or type(i) is not int
            or not 0 <= i < episodes
            or i in done
            or type(row.get("success")) is not bool
        ):
            raise ValueError(f"Incompatible or duplicate evaluation row in {path}")
        done[i] = row
    return done
