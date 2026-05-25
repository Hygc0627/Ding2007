#!/usr/bin/env python3
"""Overlay Taylor deformation and measured shear rate for one shear run."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np


def read_float_rows(path: Path) -> list[dict[str, float]]:
    with path.open(newline="") as handle:
        rows: list[dict[str, float]] = []
        for row in csv.DictReader(handle):
            rows.append({key: float(value) for key, value in row.items()})
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    return rows


def plot(path: Path, deformation_rows: list[dict[str, float]],
         shear_rows: list[dict[str, float]], reference_d: float | None) -> None:
    cache_dir = Path("artifacts/matplotlib_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_d = np.asarray([row["time"] for row in deformation_rows], dtype=float)
    d_mask = np.asarray([row["D_mask"] for row in deformation_rows], dtype=float)
    d_contour = np.asarray([row.get("D_contour", np.nan)
                            for row in deformation_rows], dtype=float)
    t_g = np.asarray([row["time"] for row in shear_rows], dtype=float)
    gamma_full = np.asarray([row["gamma_full"] for row in shear_rows], dtype=float)
    gamma_center = np.asarray([row["gamma_center"] for row in shear_rows], dtype=float)
    gamma_outer = np.asarray([row["gamma_outer_avg"] for row in shear_rows], dtype=float)

    fig, ax_d = plt.subplots(figsize=(7.0, 4.4), dpi=160)
    ax_g = ax_d.twinx()
    ax_d.plot(t_d, d_mask, "o-", markersize=2.8, label="D mask")
    if np.any(np.isfinite(d_contour)):
        ax_d.plot(t_d, d_contour, "s-", markersize=2.8, label="D contour")
    if reference_d is not None:
        ax_d.axhline(reference_d, color="0.25", linestyle=":",
                     label=f"reference D={reference_d:g}")

    ax_g.plot(t_g, gamma_full, "-", color="tab:green", linewidth=1.5,
              label="gamma full")
    ax_g.plot(t_g, gamma_center, "--", color="tab:red", linewidth=1.5,
              label="gamma center")
    ax_g.plot(t_g, gamma_outer, ":", color="tab:purple", linewidth=1.6,
              label="gamma outer")
    ax_g.axhline(1.0, color="0.45", linewidth=1.0, linestyle="-.")

    ax_d.set_xlabel(r"shear time $\dot{\gamma}t$")
    ax_d.set_ylabel(r"Taylor deformation $D$")
    ax_g.set_ylabel(r"measured shear rate")
    ax_d.grid(True, alpha=0.28, linewidth=0.6)
    lines_d, labels_d = ax_d.get_legend_handles_labels()
    lines_g, labels_g = ax_g.get_legend_handles_labels()
    ax_d.legend(lines_d + lines_g, labels_d + labels_g, frameon=False, ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--reference-d", type=float, default=0.4448)
    args = parser.parse_args()

    output_dir = args.output_dir or args.run_dir / "postprocess"
    deformation_csv = output_dir / "taylor_deformation.csv"
    shear_csv = output_dir / "effective_shear_rate.csv"
    if not deformation_csv.exists():
        raise FileNotFoundError(deformation_csv)
    if not shear_csv.exists():
        raise FileNotFoundError(shear_csv)

    figure = output_dir / "deformation_vs_effective_shear_rate.png"
    plot(figure, read_float_rows(deformation_csv), read_float_rows(shear_csv),
         args.reference_d)
    print(f"wrote {figure}")
    print(f"wrote {figure.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"deformation/shear-rate plot error: {exc}", file=sys.stderr)
        raise SystemExit(1)
