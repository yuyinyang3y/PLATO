"""Check local file hashes and reject missing or unlisted files in a staging directory."""

import argparse
import hashlib
from pathlib import Path
import json


def verify(folder, entry):
    rows = (folder / "SHA256SUMS").read_text().splitlines()
    listed = {p: d for d, p in (line.split("  ", 1) for line in rows)}
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if listed != entry["files"] or set(listed) | {"SHA256SUMS"} != files:
        raise ValueError(f"Unexpected file list in {folder}")
    for path, expected in listed.items():
        p = folder / path
        if p.is_symlink() or not p.resolve().is_relative_to(folder.resolve()):
            raise ValueError(path)
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(16 << 20), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {p}")
    print(folder.name, len(listed), "files verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.root.parent / "release-manifest.json").read_text())
    if {p.name for p in args.root.iterdir()} != {entry["name"] for entry in manifest}:
        raise ValueError("Unexpected release directories")
    for entry in manifest:
        verify(args.root / entry["name"], entry)
