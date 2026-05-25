#!/usr/bin/env python3
"""Postprocess Ding 2007 Rayleigh-Taylor phase-field snapshots."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np


DING_FIG6_TIMES = [0.0, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]


def step_from_name(path: Path) -> int:
    match = re.search(r"C_(\d+)\.csv$", path.name)
    if match is None:
        raise ValueError(f"cannot parse step from {path}")
    return int(match.group(1))


def read_step_times(run_dir: Path, dt: float) -> dict[int, float]:
    times: dict[int, float] = {0: 0.0}
    diagnostics = run_dir / "diagnostics.csv"
    if diagnostics.exists() and diagnostics.stat().st_size > 0:
        with diagnostics.open(newline="") as handle:
            for row in csv.DictReader(handle):
                times[int(row["step"])] = float(row["time"])
    for path in run_dir.glob("C_*.csv"):
        step = step_from_name(path)
        times.setdefault(step, step * dt)
    return times


def load_phase(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    x = np.unique(data["x"])
    y = np.unique(data["y"])
    c = data["C"].reshape((len(y), len(x)))
    return x, y, c


def available_snapshots(run_dir: Path, dt: float) -> list[dict[str, object]]:
    times = read_step_times(run_dir, dt)
    rows: list[dict[str, object]] = []
    for path in sorted(run_dir.glob("C_*.csv")):
        step = step_from_name(path)
        rows.append({"step": step, "time": times.get(step, step * dt), "path": path})
    if not rows:
        raise FileNotFoundError(f"no C_*.csv snapshots found in {run_dir}")
    return rows


def select_targets(
    rows: list[dict[str, object]], *, available_only: bool = False
) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    max_time = max(float(row["time"]) for row in rows)
    output_spacing = min(
        (
            abs(float(b["time"]) - float(a["time"]))
            for a, b in zip(rows, rows[1:])
            if abs(float(b["time"]) - float(a["time"])) > 0.0
        ),
        default=0.0,
    )
    future_tolerance = 0.5 * output_spacing
    for target in DING_FIG6_TIMES:
        if available_only and target > max_time + future_tolerance:
            continue
        row = min(rows, key=lambda item: abs(float(item["time"]) - target))
        selected.append(
            {
                "target_time": target,
                "step": int(row["step"]),
                "actual_time": float(row["time"]),
                "path": row["path"],
                "time_error": float(row["time"]) - target,
            }
        )
    return selected


def write_target_table(path: Path, selected: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["target_time", "actual_time", "step", "time_error", "file"],
        )
        writer.writeheader()
        for row in selected:
            writer.writerow(
                {
                    "target_time": row["target_time"],
                    "actual_time": row["actual_time"],
                    "step": row["step"],
                    "time_error": row["time_error"],
                    "file": Path(row["path"]).name,
                }
            )


def plot_cloud_panels(path: Path, selected: list[dict[str, object]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(9.0, 10.0), constrained_layout=True)
    image = None
    for ax, row in zip(axes.ravel(), selected):
        x, y, c = load_phase(Path(row["path"]))
        image = ax.imshow(
            c,
            origin="lower",
            extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
            vmin=0.0,
            vmax=1.0,
            cmap="RdBu_r",
            interpolation="nearest",
            aspect="equal",
        )
        ax.contour(x, y, c, levels=[0.5], colors="black", linewidths=0.8)
        ax.set_title(
            f"t={float(row['target_time']):g}\n"
            f"step {int(row['step'])}, t={float(row['actual_time']):.5f}"
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 4.0)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 2.0, 4.0])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.82, label="C")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_interface_panels(path: Path, selected: list[dict[str, object]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(9.0, 10.0), constrained_layout=True)
    for ax, row in zip(axes.ravel(), selected):
        x, y, c = load_phase(Path(row["path"]))
        ax.contour(x, y, c, levels=[0.5], colors="black", linewidths=1.0)
        ax.set_title(
            f"t={float(row['target_time']):g}\n"
            f"step {int(row['step'])}, t={float(row['actual_time']):.5f}"
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 4.0)
        ax.set_aspect("equal")
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 2.0, 4.0])
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_ding_interface_panels(path: Path, selected: list[dict[str, object]]) -> None:
    """Paper-style C=0.5 interface panels for Ding 2007 Fig. 6 comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 9.2), constrained_layout=True)
    for ax, row in zip(axes.ravel(), selected):
        x, y, c = load_phase(Path(row["path"]))
        ax.contour(
            x,
            y,
            c,
            levels=[0.5],
            colors="black",
            linewidths=0.45,
            antialiased=True,
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 4.0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {float(row['actual_time']):.3f}", fontsize=9, pad=2)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("black")
    for ax in axes.ravel()[len(selected):]:
        ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_ding_interface_large(path: Path, selected: list[dict[str, object]]) -> None:
    """Large single-row interface panels to expose small roll-up structures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not selected:
        return
    fig, axes = plt.subplots(
        1,
        len(selected),
        figsize=(1.55 * len(selected), 6.2),
        squeeze=False,
        constrained_layout=True,
    )
    for ax, row in zip(axes.ravel(), selected):
        x, y, c = load_phase(Path(row["path"]))
        ax.contour(
            x,
            y,
            c,
            levels=[0.5],
            colors="black",
            linewidths=0.38,
            antialiased=True,
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 4.0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {float(row['actual_time']):.3f}", fontsize=8, pad=2)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("black")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=700, bbox_inches="tight", pad_inches=0.015)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def plot_ding_phase_panels(path: Path, selected: list[dict[str, object]]) -> None:
    """Ding Fig. 6 style two-color phase panels with a visible diffuse band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "ding_rt_phase",
        [
            (0.0, "#0022ff"),
            (0.43, "#0022ff"),
            (0.50, "#00d060"),
            (0.57, "#ffe400"),
            (1.0, "#ff0000"),
        ],
    )
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 9.2), constrained_layout=True)
    for ax, row in zip(axes.ravel(), selected):
        x, y, c = load_phase(Path(row["path"]))
        ax.imshow(
            c,
            origin="lower",
            extent=[float(x[0]), float(x[-1]), float(y[0]), float(y[-1])],
            vmin=0.0,
            vmax=1.0,
            cmap=cmap,
            interpolation="nearest",
            aspect="equal",
        )
        ax.contour(
            x,
            y,
            c,
            levels=[0.5],
            colors="#ffe400",
            linewidths=0.35,
            antialiased=True,
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 4.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t={float(row['actual_time']):.3f}", fontsize=9, pad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes.ravel()[len(selected):]:
        ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dt", type=float, default=0.00035)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--available-only",
        action="store_true",
        help="only plot Ding target times reached by the available snapshots",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir.resolve() if args.out_dir else run_dir / "postprocess"

    rows = available_snapshots(run_dir, args.dt)
    selected = select_targets(rows, available_only=args.available_only)

    write_target_table(out_dir / "ding_fig6_target_status.csv", selected)
    plot_cloud_panels(out_dir / "rayleigh_taylor_ding_fig6_cloud_panels.png", selected)
    plot_interface_panels(
        out_dir / "rayleigh_taylor_ding_fig6_interface_panels.png", selected
    )
    plot_ding_interface_panels(
        out_dir / "rayleigh_taylor_ding_fig6_interface_paper_style.png", selected
    )
    plot_ding_interface_large(
        out_dir / "rayleigh_taylor_ding_fig6_interface_large.png", selected
    )
    plot_ding_phase_panels(
        out_dir / "rayleigh_taylor_ding_fig6_phase_paper_style.png", selected
    )

    summary = [
        f"run_dir: {run_dir}",
        f"available_snapshots: {len(rows)}",
        "Ding Fig. 6 target time matching:",
    ]
    for row in selected:
        summary.append(
            f"  target t={float(row['target_time']):.5f}, "
            f"actual t={float(row['actual_time']):.5f}, "
            f"step={int(row['step'])}, file={Path(row['path']).name}"
        )
    summary.extend(
        [
            "",
            "Paper-style figures:",
            "  rayleigh_taylor_ding_fig6_interface_paper_style.png",
            "  rayleigh_taylor_ding_fig6_interface_large.png",
            "  rayleigh_taylor_ding_fig6_phase_paper_style.png",
            "These figures plot only the C=0.5 interface, with equal aspect ratio,",
            "thin black contour lines, high DPI, and no phase-field color fill.",
            "The phase_paper_style figure uses Ding-like red/blue phases with a",
            "narrow green/yellow diffuse-interface band.",
        ]
    )
    (out_dir / "rayleigh_taylor_postprocess_summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
