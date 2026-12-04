"""Load the single national Irish BER CSV used by this study."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DEFAULT_DATA_PATTERNS


class BERDataLoader:
    def __init__(self, data_file: str | Path | None = None, data_dir: str | Path = "data"):
        self.data_file = Path(data_file) if data_file else None
        self.data_dir = Path(data_dir)

    def discover_file(self) -> Path:
        if self.data_file:
            if not self.data_file.exists():
                raise FileNotFoundError(f"Data file not found: {self.data_file}")
            return self.data_file
        matches: list[Path] = []
        for pattern in DEFAULT_DATA_PATTERNS:
            matches.extend(sorted(self.data_dir.glob(pattern)))
        matches = list(dict.fromkeys(matches))
        if not matches:
            raise FileNotFoundError(
                "Could not find the Irish BER CSV. Put 'Cleaded and validated EPC dataset*.csv' "
                f"inside {self.data_dir.resolve()} or pass --data-file explicitly."
            )
        if len(matches) > 1:
            listed = "\n".join(f" - {p}" for p in matches)
            raise RuntimeError(
                "Multiple candidate BER datasets were found. Pass --data-file explicitly "
                "so the analysed snapshot is unambiguous:\n" + listed
            )
        self.data_file = matches[0]
        return self.data_file

    def load(self, *, usecols: Iterable[str] | None = None, nrows: int | None = None) -> pd.DataFrame:
        path = self.discover_file()
        print(f"Loading Irish BER data: {path}")
        df = pd.read_csv(path, low_memory=False, usecols=usecols, nrows=nrows)
        # Remove BOM/accidental whitespace without changing the published names otherwise.
        df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
        print(f"Loaded {len(df):,} rows × {len(df.columns):,} columns")
        return df
