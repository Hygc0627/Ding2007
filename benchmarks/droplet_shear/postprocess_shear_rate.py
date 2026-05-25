#!/usr/bin/env python3
"""Measure effective shear rates from saved droplet-shear velocity snapshots."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from pathlib import Path

import numpy as np


def step_from_name(path: Path) -> int:
    match = re.search(r"velocity_(\d+)\.csv$", path.name)
    if match is None:
        raise ValueError(f"cannot parse step from {path}")
    return int(match.group(1))


def read_step_times(run_dir: Path) -> dict[int, float]:
    diagnostics = run_dir / "diagnostics.csv"
    times: dict[int, float] = {0: 0.0}
    if diagnostics.exists() and diagnostics.stat().st_size > 0:
        with diagnostics.open(newline="") as handle:
            for row in csv.DictReader(handle):
                times[int(row["step"])] = float(row["time"])
    return times


def read_option_value(run_dir: Path, key: str) -> float | None:
    for name in ("options.opts", "run.opts"):
        path = run_dir / name
        if not path.exists():
            continue
        with path.open() as handle:
            for line in handle:
                fields = line.split()
                if len(fields) >= 2 and fields[0] == key:
                    return float(fields[1])
    return None


def load_mean_u_profile(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None,
                         encoding=None)
    if data.size == 0:
        raise ValueError(f"empty velocity file: {path}")
    component = data["component"]
    mask = component == "u"
    y = np.asarray(data["y"][mask], dtype=float)
    u = np.asarray(data["value"][mask], dtype=float)
    unique_y = np.unique(y)
    mean_u = np.empty_like(unique_y, dtype=float)
    for k, yy in enumerate(unique_y):
        mean_u[k] = float(np.mean(u[y == yy]))
    return unique_y, mean_u


def fit_slope(y: np.ndarray, u: np.ndarray,
              y_min: float | None = None,
              y_max: float | None = None) -> tuple[float, float, float, int]:
    mask = np.ones_like(y, dtype=bool)
    if y_min is not None:
        mask &= y >= y_min
    if y_max is not None:
        mask &= y <= y_max
    yy = y[mask]
    uu = u[mask]
    if len(yy) < 2:
        return math.nan, math.nan, math.nan, int(len(yy))
    matrix = np.vstack([yy, np.ones_like(yy)]).T
    slope, intercept = np.linalg.lstsq(matrix, uu, rcond=None)[0]
    residual = uu - (slope * yy + intercept)
    rms = float(np.sqrt(np.mean(residual * residual)))
    return float(slope), float(intercept), rms, int(len(yy))


def process_run(run_dir: Path, center_half_height: float,
                outer_margin: float) -> list[dict[str, float]]:
    step_times = read_step_times(run_dir)
    dt = read_option_value(run_dir, "-chns_dt") or 1.0
    ly = read_option_value(run_dir, "-chns_Ly")

    rows: list[dict[str, float]] = []
    for velocity_path in sorted(run_dir.glob("velocity_*.csv"), key=step_from_name):
        step = step_from_name(velocity_path)
        y, mean_u = load_mean_u_profile(velocity_path)
        domain_y_min = float(np.min(y))
        domain_y_max = float(np.max(y))
        height = ly if ly is not None else domain_y_max - domain_y_min
        center_y = 0.5 * (domain_y_min + domain_y_max)

        full = fit_slope(y, mean_u)
        center = fit_slope(y, mean_u, center_y - center_half_height,
                           center_y + center_half_height)
        lower = fit_slope(y, mean_u, domain_y_min, domain_y_min + outer_margin)
        upper = fit_slope(y, mean_u, domain_y_max - outer_margin, domain_y_max)
        outer_slope = math.nan
        if math.isfinite(lower[0]) and math.isfinite(upper[0]):
            outer_slope = 0.5 * (lower[0] + upper[0])

        rows.append({
            "step": step,
            "time": step_times.get(step, step * dt),
            "gamma_full": full[0],
            "intercept_full": full[1],
            "rms_full": full[2],
            "gamma_center": center[0],
            "intercept_center": center[1],
            "rms_center": center[2],
            "gamma_lower_outer": lower[0],
            "gamma_upper_outer": upper[0],
            "gamma_outer_avg": outer_slope,
            "profile_height": height,
        })
    if not rows:
        raise FileNotFoundError(f"no velocity_*.csv files found in {run_dir}")
    return rows


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "step",
        "time",
        "gamma_full",
        "intercept_full",
        "rms_full",
        "gamma_center",
        "intercept_center",
        "rms_center",
        "gamma_lower_outer",
        "gamma_upper_outer",
        "gamma_outer_avg",
        "profile_height",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot(path: Path, rows: list[dict[str, float]], nominal_gamma: float) -> None:
    cache_dir = Path("artifacts/matplotlib_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir.resolve()))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = np.asarray([row["time"] for row in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=160)
    ax.plot(time, [row["gamma_full"] for row in rows], "o-",
            markersize=2.8, label="full profile fit")
    ax.plot(time, [row["gamma_center"] for row in rows], "s-",
            markersize=2.8, label="center-band fit")
    ax.plot(time, [row["gamma_outer_avg"] for row in rows], "^-",
            markersize=2.8, label="outer-band average")
    ax.axhline(nominal_gamma, color="0.25", linestyle=":",
               label=f"nominal gamma={nominal_gamma:g}")
    ax.set_xlabel(r"shear time $\dot{\gamma}t$")
    ax.set_ylabel(r"measured shear rate")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--center-half-height", type=float, default=0.75)
    parser.add_argument("--outer-margin", type=float, default=0.75)
    parser.add_argument("--nominal-gamma", type=float, default=1.0)
    args = parser.parse_args()

    if not args.run_dir.exists():
        raise FileNotFoundError(args.run_dir)
    output_dir = args.output_dir or args.run_dir / "postprocess"
    rows = process_run(args.run_dir, args.center_half_height, args.outer_margin)
    csv_path = output_dir / "effective_shear_rate.csv"
    png_path = output_dir / "effective_shear_rate.png"
    write_csv(csv_path, rows)
    plot(png_path, rows, args.nominal_gamma)
    last = rows[-1]
    print(f"wrote {csv_path}")
    print(f"wrote {png_path}")
    print(f"wrote {png_path.with_suffix('.pdf')}")
    print(
        "final: "
        f"time={last['time']:.6g}, "
        f"gamma_full={last['gamma_full']:.6g}, "
        f"gamma_center={last['gamma_center']:.6g}, "
        f"gamma_outer_avg={last['gamma_outer_avg']:.6g}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"shear-rate postprocess error: {exc}", file=sys.stderr)
        raise SystemExit(1)
