"""Small utilities shared by the staged BER B2 workflow."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

MISSING_TEXT_TOKENS = {
    "", "NA", "N/A", "NAN", "NULL", "NONE", "NO DATA", "NOT RECORDED",
    "NOT APPLICABLE", "UNKNOWN", "-", "--",
}


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalise_token(value: Any) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    token = re.sub(r"\s+", " ", str(value).strip()).upper()
    return None if token in MISSING_TEXT_TOKENS else token


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def safe_to_csv(df: pd.DataFrame, path: str | Path, **kwargs: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, **kwargs)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.ndarray,)): return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)): return obj.isoformat()
    if isinstance(obj, Path): return str(obj)
    return str(obj)


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
