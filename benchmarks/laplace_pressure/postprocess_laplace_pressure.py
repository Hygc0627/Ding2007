#!/usr/bin/env python3
"""Measure the Laplace pressure jump from a static phase-field droplet run."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from pathlib import Path

import numpy as np


def step_from_name(path: Path, prefix: str) -> int:
    match = re.search(rf"{prefix}_(\d+)\.csv$", path.name)
    if match is None:
        raise ValueError(f"cannot parse step from {path}")
    return int(match.group(1))


def read_options(run_dir: Path) -> dict[str, float | str]:
    result: dict[str, float | str] = {}
    for name in ("options.opts", "run.opts"):
        path = run_dir / name
        if not path.exists():
            continue
        with path.open() as handle:
            for line in handle:
                fields = line.split()
                if len(fields) < 2:
                    continue
                try:
                    result[fields[0]] = float(fields[1])
                except ValueError:
                    result[fields[0]] = fields[1]
    return result


def load_scalar(path: Path, field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    x = np.unique(data["x"])
    y = np.unique(data["y"])
    values = np.asarray(data[field], dtype=float).reshape((len(y), len(x)))
    return x, y, values


def load_velocity_max(path: Path) -> tuple[float, float, float]:
    if not path.exists():
        return math.nan, math.nan, math.nan
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None,
                         encoding=None)
    values = np.asarray(data["value"], dtype=float)
    components = data["component"]
    umax = float(np.max(np.abs(values[components == "u"])))
    vmax = float(np.max(np.abs(values[components == "v"])))
    return umax, vmax, max(umax, vmax)


def latest_step(run_dir: Path) -> int:
    paths = sorted(run_dir.glob("C_*.csv"), key=lambda p: step_from_name(p, "C"))
    if not paths:
        raise FileNotFoundError(f"no C_*.csv files found in {run_dir}")
    return step_from_name(paths[-1], "C")


def grid_spacing(values: np.ndarray) -> float:
    if len(values) < 2:
        return 1.0
    return float(np.mean(np.diff(values)))


def pressure_metrics(run_dir: Path, step: int, inside_threshold: float,
                     outside_threshold: float) -> dict[str, float]:
    tag = f"{step:06d}"
    x, y, c = load_scalar(run_dir / f"C_{tag}.csv", "C")
    _, _, p = load_scalar(run_dir / f"pressure_{tag}.csv", "pressure")
    velocity_path = run_dir / f"velocity_{tag}.csv"
    dx = grid_spacing(x)
    dy = grid_spacing(y)
    cell_area = dx * dy

    inside = c >= inside_threshold
    outside = c <= outside_threshold
    if not np.any(inside):
        raise ValueError(f"no cells satisfy C >= {inside_threshold}")
    if not np.any(outside):
        raise ValueError(f"no cells satisfy C <= {outside_threshold}")

    clipped = np.clip(c, 0.0, 1.0)
    area_phase = float(np.sum(clipped) * cell_area)
    area_mask = float(np.sum(c >= 0.5) * cell_area)
    radius_phase = math.sqrt(area_phase / math.pi)
    radius_mask = math.sqrt(area_mask / math.pi)
    mean_inside = float(np.mean(p[inside]))
    mean_outside = float(np.mean(p[outside]))
    delta_p = mean_inside - mean_outside
    umax, vmax, speed = load_velocity_max(velocity_path)

    return {
        "step": float(step),
        "dx": dx,
        "dy": dy,
        "inside_threshold": inside_threshold,
        "outside_threshold": outside_threshold,
        "inside_cell_count": float(np.sum(inside)),
        "outside_cell_count": float(np.sum(outside)),
        "area_phase": area_phase,
        "area_mask": area_mask,
        "radius_phase": radius_phase,
        "radius_mask": radius_mask,
        "pressure_inside_mean": mean_inside,
        "pressure_outside_mean": mean_outside,
        "pressure_inside_std": float(np.std(p[inside])),
        "pressure_outside_std": float(np.std(p[outside])),
        "delta_p_inside_minus_outside": delta_p,
        "max_abs_u": umax,
        "max_abs_v": vmax,
        "max_speed": speed,
    }


def add_expected_values(row: dict[str, float],
                        options: dict[str, float | str]) -> None:
    cn = float(options.get("-chns_Cn", math.nan))
    re_value = float(options.get("-chns_Re", math.nan))
    ca = float(options.get("-chns_Ca", math.nan))
    scale = options.get("-chns_surface_tension_scale")
    if scale is None and math.isfinite(cn) and math.isfinite(re_value) and math.isfinite(ca):
        scale = (6.0 * math.sqrt(2.0) / cn) / (re_value * ca)
    scale_value = float(scale) if scale is not None else math.nan
    unscaled_sigma = math.sqrt(2.0) * cn / 12.0 if math.isfinite(cn) else math.nan
    effective_sigma = scale_value * unscaled_sigma
    expected_phase = effective_sigma / row["radius_phase"]
    expected_mask = effective_sigma / row["radius_mask"]
    row["Cn"] = cn
    row["Re"] = re_value
    row["Ca"] = ca
    row["surface_tension_scale"] = scale_value
    row["unscaled_sigma"] = unscaled_sigma
    row["effective_sigma"] = effective_sigma
    row["expected_delta_p_phase_radius"] = expected_phase
    row["expected_delta_p_mask_radius"] = expected_mask
    row["delta_p_over_expected_phase_radius"] = (
        row["delta_p_inside_minus_outside"] / expected_phase
        if expected_phase != 0.0 else math.nan
    )
    row["abs_delta_p_over_expected_phase_radius"] = (
        abs(row["delta_p_inside_minus_outside"]) / expected_phase
        if expected_phase != 0.0 else math.nan
    )


def write_summary(path: Path, row: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(row.keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def radial_pressure_plot(path: Path, run_dir: Path, step: int, bins: int,
                         row: dict[str, float]) -> None:
    cache_dir = Path("artifacts/matplotlib_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    options = read_options(run_dir)
    cx = float(options.get("-chns_droplet_cx", 0.5))
    cy = float(options.get("-chns_droplet_cy", 0.5))
    radius = float(options.get("-chns_droplet_radius", math.nan))
    tag = f"{step:06d}"
    x, y, _ = load_scalar(run_dir / f"C_{tag}.csv", "C")
    _, _, p = load_scalar(run_dir / f"pressure_{tag}.csv", "pressure")
    xx, yy = np.meshgrid(x, y)
    rr = np.hypot(xx - cx, yy - cy).ravel()
    pp = p.ravel()
    edges = np.linspace(0.0, float(np.max(rr)), bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    means = np.full(bins, np.nan)
    for i in range(bins):
        mask = (rr >= edges[i]) & (rr < edges[i + 1])
        if np.any(mask):
            means[i] = float(np.mean(pp[mask]))

    fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=160)
    ax.plot(centers, means, "o-", markersize=2.8)
    if math.isfinite(radius):
        ax.axvline(radius, color="0.25", linestyle=":", label=f"R={radius:g}")
    outside = row["pressure_outside_mean"]
    expected_inside = outside + row["expected_delta_p_phase_radius"]
    ax.axhline(outside, color="0.35", linestyle="--", linewidth=1.0,
               label="theory outside level")
    ax.axhline(expected_inside, color="tab:red", linestyle="--", linewidth=1.0,
               label="theory inside level")
    ax.legend(frameon=False)
    ax.set_xlabel("radius")
    ax.set_ylabel("mean pressure")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def laplace_jump_plot(path: Path, row: dict[str, float]) -> None:
    cache_dir = Path("artifacts/matplotlib_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    numerical = row["delta_p_inside_minus_outside"]
    expected = row["expected_delta_p_phase_radius"]
    rel_error = abs(numerical - expected) / expected if expected != 0.0 else math.nan

    fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=160)
    labels = ["numerical", "theory"]
    values = [numerical, expected]
    colors = ["tab:blue", "tab:red"]
    bars = ax.bar(labels, values, color=colors, alpha=0.86, width=0.55)
    ax.set_ylabel("Laplace pressure jump")
    ax.set_title(
        f"Delta p: numerical/theory = {numerical / expected:.4f}, "
        f"rel. error = {rel_error:.2%}"
    )
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() * 0.5, value,
                f"{value:.6g}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=-1)
    parser.add_argument("--inside-threshold", type=float, default=0.95)
    parser.add_argument("--outside-threshold", type=float, default=0.05)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--radial-bins", type=int, default=120)
    args = parser.parse_args()

    if not args.run_dir.exists():
        raise FileNotFoundError(args.run_dir)
    step = latest_step(args.run_dir) if args.step < 0 else args.step
    output_dir = args.output_dir or args.run_dir / "postprocess"
    row = pressure_metrics(args.run_dir, step, args.inside_threshold,
                           args.outside_threshold)
    add_expected_values(row, read_options(args.run_dir))
    summary_path = output_dir / "laplace_pressure_summary.csv"
    figure_path = output_dir / "radial_pressure.png"
    jump_figure_path = output_dir / "laplace_pressure_jump.png"
    write_summary(summary_path, row)
    radial_pressure_plot(figure_path, args.run_dir, step, args.radial_bins, row)
    laplace_jump_plot(jump_figure_path, row)
    print(f"wrote {summary_path}")
    print(f"wrote {figure_path}")
    print(f"wrote {figure_path.with_suffix('.pdf')}")
    print(f"wrote {jump_figure_path}")
    print(f"wrote {jump_figure_path.with_suffix('.pdf')}")
    print(
        "Laplace pressure: "
        f"step={step}, "
        f"delta_p={row['delta_p_inside_minus_outside']:.8g}, "
        f"expected={row['expected_delta_p_phase_radius']:.8g}, "
        f"ratio={row['delta_p_over_expected_phase_radius']:.8g}, "
        f"abs_ratio={row['abs_delta_p_over_expected_phase_radius']:.8g}, "
        f"max_speed={row['max_speed']:.8g}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"laplace pressure postprocess error: {exc}", file=sys.stderr)
        raise SystemExit(1)
