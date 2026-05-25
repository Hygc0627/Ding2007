#!/usr/bin/env python3
"""Plot static-droplet surface-tension force against its radial theory."""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path

import numpy as np


def infer_n(path: Path) -> int:
    match = re.search(r"profile_N(\d+)\.csv$", path.name)
    if match is None:
        raise ValueError(f"cannot infer N from {path.name}")
    return int(match.group(1))


def load_summary(path: Path) -> dict[str, float]:
    result: dict[str, float] = {}
    if not path.exists():
        return result
    with path.open() as handle:
        for line in handle:
            fields = line.split()
            if len(fields) != 2:
                continue
            try:
                result[fields[0]] = float(fields[1])
            except ValueError:
                continue
    return result


def cumulative_trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(y, dtype=float)
    if len(y) < 2:
        return out
    dx = np.diff(x)
    out[1:] = np.cumsum(0.5 * (y[:-1] + y[1:]) * dx)
    return out


def make_plots(profile_path: Path, output_dir: Path) -> tuple[Path, Path]:
    cache_dir = Path("artifacts/matplotlib_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.genfromtxt(profile_path, delimiter=",", names=True)
    r = np.asarray(data["r"], dtype=float)
    numerical = np.asarray(data["avg_fr"], dtype=float)
    expected = np.asarray(data["expected_fr"], dtype=float)
    count = np.asarray(data["count"], dtype=float)
    valid = count > 0
    n = infer_n(profile_path)
    summary = load_summary(profile_path.with_name(f"summary_N{n}.txt"))
    radius = summary.get("radius", math.nan)
    jump_theory = summary.get("laplace_jump_theory", math.nan)
    jump_num = summary.get("laplace_jump_from_force", math.nan)
    rel_error = summary.get("laplace_jump_relative_error", math.nan)

    output_dir.mkdir(parents=True, exist_ok=True)
    force_path = output_dir / f"surface_tension_force_profile_N{n}.png"
    fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=160)
    ax.plot(r[valid], numerical[valid], "o", markersize=2.4, label="numerical")
    ax.plot(r, expected, "-", linewidth=1.5, label="theory")
    if math.isfinite(radius):
        ax.axvline(radius, color="0.25", linestyle=":", linewidth=1.0, label=f"R={radius:g}")
    ax.set_xlabel("radius")
    ax.set_ylabel("radial capillary force density")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(force_path)
    fig.savefig(force_path.with_suffix(".pdf"))
    plt.close(fig)

    jump_path = output_dir / f"laplace_jump_from_surface_tension_N{n}.png"
    numerical_jump_r = -cumulative_trapezoid(numerical, r)
    expected_jump_r = -cumulative_trapezoid(expected, r)
    fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=160)
    ax.plot(r[valid], numerical_jump_r[valid], "o", markersize=2.4, label="numerical integral")
    ax.plot(r, expected_jump_r, "-", linewidth=1.5, label="theory integral")
    if math.isfinite(jump_theory):
        ax.axhline(jump_theory, color="tab:red", linestyle="--", linewidth=1.0,
                   label=f"theory total={jump_theory:.6g}")
    if math.isfinite(jump_num):
        ax.axhline(jump_num, color="tab:blue", linestyle="--", linewidth=1.0,
                   label=f"numerical total={jump_num:.6g}")
    title = "Laplace jump from integrated surface-tension force"
    if math.isfinite(rel_error):
        title += f" (rel. error {rel_error:.2%})"
    ax.set_title(title)
    ax.set_xlabel("radius")
    ax.set_ylabel("- integral f_r dr")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(jump_path)
    fig.savefig(jump_path.with_suffix(".pdf"))
    plt.close(fig)

    return force_path, jump_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if not args.profile.exists():
        raise FileNotFoundError(args.profile)
    output_dir = args.output_dir or args.profile.parent
    force_path, jump_path = make_plots(args.profile, output_dir)
    print(f"wrote {force_path}")
    print(f"wrote {force_path.with_suffix('.pdf')}")
    print(f"wrote {jump_path}")
    print(f"wrote {jump_path.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"surface-tension kernel plot error: {exc}", file=sys.stderr)
        raise SystemExit(1)
