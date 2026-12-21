"""Helpers for selecting the official LIBERO-Plus checkout safely."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
import re
import sys
from typing import Any, Iterable

import yaml


LIBEROPLUS_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)
LIBEROPLUS_EXPECTED_COUNTS = {
    "libero_spatial": 2402,
    "libero_object": 2518,
    "libero_goal": 2591,
    "libero_10": 2519,
}


def ensure_liberoplus_root(
    libero_plus_root: str, config_dir: str | None = None
) -> Path:
    """Validate and activate a LIBERO-Plus checkout for this process."""
    root = Path(libero_plus_root).expanduser().resolve()
    package_dir = root / "libero" / "libero"
    required = (
        package_dir / "__init__.py",
        package_dir / "bddl_files",
        package_dir / "init_files",
        package_dir / "assets",
        package_dir / "benchmark" / "task_classification.json",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete LIBERO-Plus checkout under {root}; missing: "
            + ", ".join(missing)
        )

    loaded = sys.modules.get("libero")
    loaded_file = getattr(loaded, "__file__", None)
    if loaded_file and not _is_relative_to(Path(loaded_file).resolve(), root):
        raise RuntimeError(
            "Original LIBERO was imported before LIBERO-Plus: "
            f"{loaded_file}. Start a fresh process."
        )

    root_text = str(root)
    sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry) != root_text]
    sys.path.insert(0, root_text)
    os.environ["LIBERO_PLUS_ROOT"] = root_text

    if config_dir is None:
        config_dir = os.environ.get("LIBERO_CONFIG_PATH")
    if config_dir is None:
        config_dir = os.path.join("/tmp", f"wallx-liberoplus-{os.getuid()}")
    config_path = Path(config_dir).expanduser().resolve()
    os.environ["LIBERO_CONFIG_PATH"] = str(config_path)
    _ensure_config(root, config_path)
    return root


def assert_liberoplus_import(root: str | os.PathLike[str]) -> Path:
    import libero.libero as libero_package

    package_file = Path(libero_package.__file__).resolve()
    expected_root = Path(root).expanduser().resolve()
    if not _is_relative_to(package_file, expected_root):
        raise RuntimeError(
            f"LIBERO-Plus import isolation failed: {package_file} is not under "
            f"{expected_root}"
        )
    return package_file


def metadata_path(root: str | os.PathLike[str]) -> Path:
    return (
        Path(root).expanduser().resolve()
        / "libero"
        / "libero"
        / "benchmark"
        / "task_classification.json"
    )


def load_liberoplus_metadata(
    root: str | os.PathLike[str], suite_name: str
) -> list[dict[str, Any]]:
    with metadata_path(root).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    rows = payload.get(suite_name)
    if not isinstance(rows, list):
        raise ValueError(f"No LIBERO-Plus metadata list for {suite_name!r}")
    return rows


def validate_liberoplus_suite(task_suite, metadata: list[dict], suite: str) -> None:
    expected = LIBEROPLUS_EXPECTED_COUNTS[suite]
    if task_suite.n_tasks != len(metadata) or len(metadata) != expected:
        raise ValueError(
            f"{suite} task/metadata count mismatch: suite={task_suite.n_tasks}, "
            f"metadata={len(metadata)}, expected={expected}"
        )
    for index, row in enumerate(metadata):
        task_name = task_suite.get_task(index).name
        if row.get("name") != task_name:
            raise ValueError(
                f"{suite} metadata order mismatch at {index}: "
                f"{row.get('name')!r} != {task_name!r}"
            )


def canonical_liberoplus_instruction(
    task_description: str, metadata: dict[str, Any] | None
) -> str:
    """Strip perturbation bookkeeping while retaining language perturbations."""
    category = str((metadata or {}).get("category", ""))
    if _normalize(category) == _normalize("Language Instructions"):
        return task_description.strip()

    text = task_description.replace("_", " ").strip()
    markers = (
        r"\s+table\s+\d+",
        r"\s+tb\s+\d+",
        r"\s+view\s+",
        r"\s+initstate\s+",
        r"\s+noise\s+",
        r"\s+light\s+",
        r"\s+language\s+",
        r"\s+objtex\s+",
        r"\s+add\s+",
        r"\s+level\s*\d*",
        r"\s+moved(?:\s+|$)",
    )
    cut = len(text)
    for pattern in markers:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            cut = min(cut, match.start())
    cleaned = text[:cut].strip(" ._-")
    if not cleaned:
        raise ValueError(
            f"Could not derive LIBERO-Plus instruction from {task_description!r}"
        )
    return cleaned


def canonical_category(requested: str, available: Iterable[str]) -> str:
    normalized = _normalize(requested)
    candidates = sorted(set(available))
    for candidate in candidates:
        if _normalize(candidate) == normalized:
            return candidate
    raise ValueError(
        f"Unknown LIBERO-Plus category {requested!r}; available: "
        + ", ".join(candidates)
    )


@contextmanager
def liberoplus_torch_load_compat():
    """Allow upstream Plus to load legacy pickled initial-state files."""
    import torch

    original = torch.load

    def compatible_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = compatible_load
    try:
        yield
    finally:
        torch.load = original


def _normalize(value: str) -> str:
    return " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _ensure_config(root: Path, config_dir: Path) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "config.yaml"
    package_dir = root / "libero" / "libero"
    payload = {
        "benchmark_root": str(package_dir),
        "bddl_files": str(package_dir / "bddl_files"),
        "init_states": str(package_dir / "init_files"),
        "datasets": str(root / "libero" / "datasets"),
        "assets": str(package_dir / "assets"),
    }
    if config_file.exists():
        with config_file.open(encoding="utf-8") as stream:
            if yaml.safe_load(stream) == payload:
                return
    temporary = config_dir / f".config.yaml.{os.getpid()}.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(payload, stream)
    os.replace(temporary, config_file)
