#!/usr/bin/env python3
"""Postprocess droplet-in-shear deformation from saved phase-field snapshots."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np


def step_from_name(path: Path) -> int:
    match = re.search(r"C_(\d+)\.csv$", path.name)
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


def metadata_value(run_dir: Path, key: str, default: float) -> float:
    metadata = run_dir / "metadata.json"
    if not metadata.exists():
        return default
    with metadata.open() as handle:
        data = json.load(handle)
    return float(data.get("solver_parameters", {}).get(key, default))


def reference_value(run_dir: Path, key: str) -> float | None:
    metadata = run_dir / "metadata.json"
    if not metadata.exists():
        return None
    with metadata.open() as handle:
        data = json.load(handle)
    value = data.get("pdf_reference_parameters", {}).get(key)
    return None if value is None else float(value)


def load_phase(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    x = np.unique(data["x"])
    y = np.unique(data["y"])
    c = data["C"].reshape((len(y), len(x)))
    return x, y, c


def acute_angle_degrees(vector: np.ndarray) -> float:
    angle = math.degrees(math.atan2(float(vector[1]), float(vector[0])))
    return abs((angle + 90.0) % 180.0 - 90.0)


def weighted_moment_metrics(x: np.ndarray, y: np.ndarray, weight: np.ndarray,
                            prefix: str) -> dict[str, float]:
    xx, yy = np.meshgrid(x, y)
    w = weight.astype(float)
    mass = float(np.sum(w))
    if mass <= 0.0:
        raise ValueError("phase field has zero positive mass")

    xc = float(np.sum(w * xx) / mass)
    yc = float(np.sum(w * yy) / mass)
    dx = xx - xc
    dy = yy - yc
    cov = np.array(
        [
            [np.sum(w * dx * dx) / mass, np.sum(w * dx * dy) / mass],
            [np.sum(w * dx * dy) / mass, np.sum(w * dy * dy) / mass],
        ],
        dtype=float,
    )
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    major = math.sqrt(max(float(values[0]), 0.0))
    minor = math.sqrt(max(float(values[1]), 0.0))
    deformation = (major - minor) / (major + minor) if major + minor > 0.0 else 0.0
    return {
        f"D_{prefix}": deformation,
        f"theta_{prefix}_deg": acute_angle_degrees(vectors[:, 0]),
        f"centroid_{prefix}_x": xc,
        f"centroid_{prefix}_y": yc,
        f"area_{prefix}": mass,
    }


def moment_metrics(x: np.ndarray, y: np.ndarray, c: np.ndarray,
                   level: float) -> dict[str, float]:
    metrics = weighted_moment_metrics(x, y, (c >= level).astype(float), "mask")
    metrics.update(weighted_moment_metrics(x, y, np.clip(c, 0.0, 1.0), "phase"))
    return metrics


def longest_contour_segment(x: np.ndarray, y: np.ndarray, c: np.ndarray,
                            level: float) -> np.ndarray | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xx, yy = np.meshgrid(x, y)
    fig, ax = plt.subplots()
    try:
        contour_set = ax.contour(xx, yy, c, levels=[level])
        segments = contour_set.allsegs[0] if contour_set.allsegs else []
    finally:
        plt.close(fig)
    if not segments:
        return None
    return max((np.asarray(segment) for segment in segments), key=len)


def contour_metrics(x: np.ndarray, y: np.ndarray, c: np.ndarray,
                    level: float) -> dict[str, float]:
    points = longest_contour_segment(x, y, c, level)
    if points is None or len(points) < 4:
        return {
            "D_contour": math.nan,
            "theta_contour_deg": math.nan,
            "major_length": math.nan,
            "minor_length": math.nan,
            "contour_points": 0,
        }

    centered = points - np.mean(points, axis=0)
    cov = centered.T @ centered / float(len(points))
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    vectors = vectors[:, order]
    major_axis = vectors[:, 0]
    minor_axis = vectors[:, 1]
    major_projection = points @ major_axis
    minor_projection = points @ minor_axis
    major_length = float(np.max(major_projection) - np.min(major_projection))
    minor_length = float(np.max(minor_projection) - np.min(minor_projection))
    deformation = (
        (major_length - minor_length) / (major_length + minor_length)
        if major_length + minor_length > 0.0
        else math.nan
    )
    return {
        "D_contour": deformation,
        "theta_contour_deg": acute_angle_degrees(major_axis),
        "major_length": major_length,
        "minor_length": minor_length,
        "contour_points": int(len(points)),
    }


def write_summary_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "time",
        "D_mask",
        "D_phase",
        "D_contour",
        "theta_mask_deg",
        "theta_phase_deg",
        "theta_contour_deg",
        "major_length",
        "minor_length",
        "centroid_mask_x",
        "centroid_mask_y",
        "centroid_phase_x",
        "centroid_phase_y",
        "area_mask",
        "area_phase",
        "contour_points",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, math.nan) for name in fieldnames})


def write_combined_csv(path: Path, cases: list[tuple[str, list[dict[str, float]]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case",
        "step",
        "time",
        "D_mask",
        "D_phase",
        "theta_mask_deg",
        "theta_phase_deg",
        "area_mask",
        "area_phase",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for label, rows in cases:
            for row in rows:
                out = {name: row.get(name, math.nan) for name in fieldnames}
                out["case"] = label
                writer.writerow(out)


def plot_deformation(path: Path, rows: list[dict[str, float]],
                     reference_d: float | None, smooth_points: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = [row["time"] for row in rows]
    d_mask = [row["D_mask"] for row in rows]
    d_phase = [row["D_phase"] for row in rows]

    fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=160)
    if smooth_points > len(time):
        from scipy.interpolate import PchipInterpolator

        smooth_time = np.linspace(min(time), max(time), smooth_points)
        ax.plot(smooth_time, PchipInterpolator(time, d_mask)(smooth_time),
                "-", label=r"$C \geq 0.5$ equivalent ellipse")
        ax.plot(smooth_time, PchipInterpolator(time, d_phase)(smooth_time),
                "--", linewidth=1.4, label="diffuse phase moment")
        ax.plot(time, d_mask, "o", color=ax.lines[-2].get_color(),
                markersize=3.8, label="saved snapshots")
        ax.plot(time, d_phase, "s", color=ax.lines[-2].get_color(),
                markersize=3.2)
    else:
        ax.plot(time, d_mask, "o-", label=r"$C \geq 0.5$ equivalent ellipse")
        ax.plot(time, d_phase, "s--", linewidth=1.4, markersize=3.5,
                label="diffuse phase moment")
    if reference_d is not None:
        ax.axhline(reference_d, color="0.25", linestyle=":",
                   label=f"PDF fine-grid steady D={reference_d:g}")
    ax.set_xlabel(r"shear time $\dot{\gamma}t$")
    ax.set_ylabel(r"Taylor deformation $D=(L-B)/(L+B)$")
    ax.set_title("Droplet shear deformation")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_grid_sweep(path: Path, cases: list[tuple[str, list[dict[str, float]]]],
                    reference_d: float | None, smooth_points: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import PchipInterpolator

    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=160)
    for label, rows in cases:
        time = np.asarray([row["time"] for row in rows], dtype=float)
        deformation = np.asarray([row["D_mask"] for row in rows], dtype=float)
        if smooth_points > len(time):
            smooth_time = np.linspace(float(np.min(time)), float(np.max(time)),
                                      smooth_points)
            ax.plot(smooth_time, PchipInterpolator(time, deformation)(smooth_time),
                    "-", linewidth=1.8, label=label)
            ax.plot(time, deformation, "o", markersize=2.4,
                    color=ax.lines[-1].get_color(), alpha=0.65)
        else:
            ax.plot(time, deformation, "o-", markersize=2.8, label=label)

    if reference_d is not None:
        ax.axhline(reference_d, color="0.25", linestyle=":",
                   label=f"PDF fine-grid steady D={reference_d:g}")
    ax.set_xlabel(r"shear time $\dot{\gamma}t$")
    ax.set_ylabel(r"Taylor deformation $D=(L-B)/(L+B)$")
    ax.set_title("Droplet shear grid sweep")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def case_label(run_dir: Path) -> str:
    match = re.search(r"N0?(\d+)$", run_dir.name)
    if match:
        return f"N={int(match.group(1))}"
    return run_dir.name


def process_run(run_dir: Path, level: float) -> list[dict[str, float]]:
    step_times = read_step_times(run_dir)
    dt = metadata_value(run_dir, "dt", 1.0)

    rows: list[dict[str, float]] = []
    for phase_path in sorted(run_dir.glob("C_*.csv"), key=step_from_name):
        step = step_from_name(phase_path)
        x, y, c = load_phase(phase_path)
        row: dict[str, float] = {
            "step": float(step),
            "time": step_times.get(step, step * dt),
        }
        row.update(moment_metrics(x, y, c, level))
        row.update(contour_metrics(x, y, c, level))
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"no C_*.csv files found in {run_dir}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(
            "artifacts/benchmarks/droplet_shear/"
            "re0p1_ca0p45_alpha1_lambda1_H4R0_N128"
        ),
    )
    parser.add_argument("--run-dirs", type=Path, nargs="+", default=None)
    parser.add_argument("--level", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--smooth-points", type=int, default=400)
    parser.add_argument("--reference-d", type=float, default=0.4448)
    args = parser.parse_args()

    if args.run_dirs is not None:
        output_dir = args.output_dir or Path(
            "artifacts/benchmarks/droplet_shear/grid_sweep_cn0p7dx_pe1ocn_postprocess"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        cases: list[tuple[str, list[dict[str, float]]]] = []
        for run_dir in args.run_dirs:
            if not run_dir.exists():
                raise FileNotFoundError(run_dir)
            rows = process_run(run_dir, args.level)
            write_summary_csv(run_dir / "postprocess" / "taylor_deformation.csv",
                              rows)
            cases.append((case_label(run_dir), rows))

        combined_csv = output_dir / "taylor_deformation_grid_sweep.csv"
        figure_png = output_dir / "taylor_deformation_grid_sweep.png"
        write_combined_csv(combined_csv, cases)
        plot_grid_sweep(figure_png, cases, args.reference_d, args.smooth_points)
        print(f"wrote {combined_csv}")
        print(f"wrote {figure_png}")
        print(f"wrote {figure_png.with_suffix('.pdf')}")
        for label, rows in cases:
            print(f"{label}: final time={rows[-1]['time']:.6g}, "
                  f"D={rows[-1]['D_mask']:.6g}")
        return 0

    run_dir = args.run_dir
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    output_dir = args.output_dir or run_dir / "postprocess"
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_d = reference_value(run_dir, "reported_steady_D_fine_grid_R0_over_32")
    if reference_d is None:
        reference_d = args.reference_d

    rows = process_run(run_dir, args.level)

    summary_csv = output_dir / "taylor_deformation.csv"
    figure_png = output_dir / "taylor_deformation.png"
    write_summary_csv(summary_csv, rows)
    plot_deformation(figure_png, rows, reference_d, args.smooth_points)

    last = rows[-1]
    print(f"wrote {summary_csv}")
    print(f"wrote {figure_png}")
    print(f"wrote {figure_png.with_suffix('.pdf')}")
    print(
        "final: "
        f"time={last['time']:.6g}, "
        f"D_mask={last['D_mask']:.6g}, "
        f"D_phase={last['D_phase']:.6g}, "
        f"theta_mask={last['theta_mask_deg']:.6g} deg"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"droplet shear postprocess error: {exc}", file=sys.stderr)
        raise SystemExit(1)
