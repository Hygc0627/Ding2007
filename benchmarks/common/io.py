"""CSV and artifact I/O helpers for benchmark scripts."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Iterable, List, Mapping, Sequence


def _as_float(value: str):
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def load_csv(path: Path | str):
    """Load a CSV file.

    Pandas is used when available. A list of dictionaries is returned as a
    fallback so benchmark scripts keep working on minimal Python installs.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    try:
        import pandas as pd  # type: ignore

        return pd.read_csv(path)
    except ImportError:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            return [{key: _as_float(value) for key, value in row.items()} for row in reader]


def columns(table) -> List[str]:
    if hasattr(table, "columns"):
        return [str(name) for name in table.columns]
    if not table:
        return []
    return list(table[0].keys())


def column(table, name: str) -> List[float]:
    """Return a numeric column as a plain Python list."""

    if hasattr(table, "columns"):
        if name not in table.columns:
            raise KeyError(f"column '{name}' not found")
        return [float(value) for value in table[name].to_numpy()]
    if not table or name not in table[0]:
        raise KeyError(f"column '{name}' not found")
    return [float(row[name]) for row in table]


def require_columns(table, names: Sequence[str], source: Path | str = "table") -> None:
    missing = [name for name in names if name not in columns(table)]
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}")


def write_key_value_csv(path: Path | str, rows: Iterable[Mapping[str, object]]) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def copy_file(src: Path | str, dst: Path | str) -> Path:
    src = Path(src)
    dst = Path(dst)
    if not src.exists():
        raise FileNotFoundError(f"file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def list_files(root: Path | str, suffixes: Sequence[str]) -> List[Path]:
    root = Path(root)
    if not root.exists():
        return []
    wanted = tuple(suffixes)
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix in wanted)

