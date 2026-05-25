"""Minimal legacy ASCII VTK reader for solver-produced STRUCTURED_GRID files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def read_legacy_ascii_vtk(path: Path | str) -> Dict[str, Any]:
    """Read simple scalar/vector fields from a legacy ASCII VTK file.

    This intentionally supports only the subset emitted by this solver:
    STRUCTURED_GRID, POINTS, POINT_DATA, SCALARS, LOOKUP_TABLE, and VECTORS.
    For richer VTK files, use ParaView or meshio.
    """

    path = Path(path)
    tokens = path.read_text(encoding="utf-8").split()
    result: Dict[str, Any] = {"points": [], "scalars": {}, "vectors": {}}
    i = 0
    while i < len(tokens):
        token = tokens[i].upper()
        if token == "DIMENSIONS":
            result["dimensions"] = tuple(int(tokens[i + k]) for k in range(1, 4))
            i += 4
        elif token == "POINTS":
            count = int(tokens[i + 1])
            i += 3
            values = [float(tokens[i + k]) for k in range(3 * count)]
            result["points"] = [
                (values[k], values[k + 1], values[k + 2])
                for k in range(0, len(values), 3)
            ]
            i += 3 * count
        elif token == "SCALARS":
            name = tokens[i + 1]
            i += 4
            if i < len(tokens) and tokens[i].upper() == "LOOKUP_TABLE":
                i += 2
            point_count = _point_count(result)
            result["scalars"][name] = [float(tokens[i + k]) for k in range(point_count)]
            i += point_count
        elif token == "VECTORS":
            name = tokens[i + 1]
            i += 3
            point_count = _point_count(result)
            raw = [float(tokens[i + k]) for k in range(3 * point_count)]
            result["vectors"][name] = [
                (raw[k], raw[k + 1], raw[k + 2]) for k in range(0, len(raw), 3)
            ]
            i += 3 * point_count
        else:
            i += 1
    return result


def _point_count(result: Dict[str, Any]) -> int:
    if result.get("points"):
        return len(result["points"])
    if "dimensions" in result:
        nx, ny, nz = result["dimensions"]
        return nx * ny * nz
    raise ValueError("VTK file does not declare points before data fields")

