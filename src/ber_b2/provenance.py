"""Reproducibility manifests and leakage assertions."""
from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import (
    DATASET_PROVENANCE,
    IDENTIFIER_OR_SPLIT_COLUMNS,
    LEAKAGE_EXCLUSION_COLUMNS,
    RANDOM_STATE,
    TARGET_NAME,
)
from .utils import write_json


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str | None:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def package_versions() -> dict[str, str]:
    out = {}
    for name in ["numpy", "pandas", "sklearn", "xgboost", "shap", "joblib", "matplotlib", "pyarrow"]:
        try:
            module = __import__(name)
            out[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            out[name] = "not_installed"
    return out


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _split_sources(value: str) -> set[str]:
    return {part.strip() for part in str(value).split(";") if part.strip()}


def assert_no_leakage_sources(encoded_to_source: dict[str, str]) -> None:
    forbidden = set(LEAKAGE_EXCLUSION_COLUMNS) | set(IDENTIFIER_OR_SPLIT_COLUMNS)
    leaks: set[str] = set()
    for source in encoded_to_source.values():
        leaks.update(_split_sources(source).intersection(forbidden))
    if leaks:
        raise RuntimeError(f"Forbidden leakage/identifier source fields found in feature matrix: {sorted(leaks)}")


def write_run_manifest(
    path: str | Path,
    *,
    run_id: str,
    stage: str,
    input_files: Iterable[str | Path] = (),
    feature_set: Iterable[str] = (),
    sizes: dict | None = None,
    extra: dict | None = None,
) -> dict:
    files = [str(Path(p)) for p in input_files if p]
    manifest = {
        "run_id": run_id,
        "stage": stage,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target": TARGET_NAME,
        "positive_class": 1,
        "target_definition": "below_B2=1 for B3-G; 0 for A1-B2 on the historical Irish BER scale",
        "random_seed": RANDOM_STATE,
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": package_versions(),
        "git_commit": git_commit(),
        "input_files": files,
        "input_hashes": {p: file_sha256(p) for p in files},
        "feature_set": list(feature_set),
        "excluded_leakage_fields": sorted(LEAKAGE_EXCLUSION_COLUMNS),
        "dataset_provenance": DATASET_PROVENANCE,
        "sizes": sizes or {},
        "extra": extra or {},
    }
    write_json(manifest, path)
    return manifest
