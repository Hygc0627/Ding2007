#!/usr/bin/env python3
"""Plot Rayleigh-Taylor vorticity with the C=0.5 interface contour."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_diagnostics(case_dir: Path) -> list[dict[str, str]]:
    path = case_dir / "diagnostics.csv"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def nearest_saved_step(case_dir: Path, target_time: float) -> tuple[int, float]:
    rows = read_diagnostics(case_dir)
    available = []
    for c_path in case_dir.glob("C_*.csv"):
        step = int(c_path.stem.split("_", 1)[1])
        if (case_dir / f"velocity_{step:06d}.csv").exists():
            available.append(step)
    if not available:
        raise RuntimeError(f"no matching C_*.csv and velocity_*.csv files in {case_dir}")
    times = {int(row["step"]): float(row["time"]) for row in rows}
    step = min(available, key=lambda item: abs(times.get(item, 0.0) - target_time))
    return step, times.get(step, 0.0)


def read_c(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    nx = int(data["i"].max()) + 1
    ny = int(data["j"].max()) + 1
    x = data["x"].reshape(ny, nx)
    y = data["y"].reshape(ny, nx)
    c = data["C"].reshape(ny, nx)
    return x, y, c


def read_velocity(path: Path, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    u = np.zeros((ny, nx + 1))
    v = np.zeros((ny + 1, nx))
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            comp = row["component"]
            i = int(row["i"])
            j = int(row["j"])
            value = float(row["value"])
            if comp == "u":
                u[j, i] = value
            elif comp == "v":
                v[j, i] = value
    return u, v


def cell_center_vorticity(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    ny, nx_plus_1 = u.shape
    nx = nx_plus_1 - 1
    omega = np.zeros((ny, nx))
    for j in range(ny):
        for i in range(nx):
            dv_dx = (v[j + 1, min(i + 1, nx - 1)] + v[j, min(i + 1, nx - 1)]
                     - v[j + 1, max(i - 1, 0)] - v[j, max(i - 1, 0)]) / (4.0 * dx)
            du_dy = (u[min(j + 1, ny - 1), i + 1] + u[min(j + 1, ny - 1), i]
                     - u[max(j - 1, 0), i + 1] - u[max(j - 1, 0), i]) / (4.0 * dy)
            omega[j, i] = dv_dx - du_dy
    return omega


def plot_panel(case_dir: Path, target_times: list[float], out_path: Path) -> None:
    panels = []
    for target in target_times:
        step, actual_time = nearest_saved_step(case_dir, target)
        x, y, c = read_c(case_dir / f"C_{step:06d}.csv")
        u, v = read_velocity(case_dir / f"velocity_{step:06d}.csv", c.shape[1], c.shape[0])
        dx = float(x[0, 1] - x[0, 0])
        dy = float(y[1, 0] - y[0, 0])
        omega = cell_center_vorticity(u, v, dx, dy)
        panels.append((target, actual_time, step, x, y, c, omega))

    vmax = max(float(np.nanpercentile(np.abs(panel[-1]), 99.5)) for panel in panels)
    vmax = max(vmax, 1.0e-12)

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 8.2), squeeze=False)
    for ax, (target, actual, step, x, y, c, omega) in zip(axes[0], panels):
        im = ax.pcolormesh(x, y, omega, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.contour(x, y, c, levels=[0.5], colors="black", linewidths=1.0)
        ax.set_aspect("equal")
        ax.set_title(f"target t={target:g}\nactual t={actual:.4f}, step={step}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="vorticity")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("--times", nargs="+", type=float, default=[1.0, 1.25, 1.5])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    out_path = args.output
    if out_path is None:
        out_path = args.case_dir / "postprocess" / "rt_vorticity_interface.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_panel(args.case_dir, args.times, out_path)
    print(out_path)


if __name__ == "__main__":
    main()
