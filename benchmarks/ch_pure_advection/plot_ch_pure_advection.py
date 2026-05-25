#!/usr/bin/env python3
"""Plot CH pure-advection benchmark output."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from common.plotting import require_matplotlib  # noqa: E402


DEFAULT_INPUT = REPO_ROOT / "artifacts" / "benchmarks" / "ch_pure_advection"
DEFAULT_OUTPUT = DEFAULT_INPUT / "figures"
SNAPSHOTS = [
    ("C_t0.csv", "t=0"),
    ("C_t025.csv", "t=T/4"),
    ("C_t050.csv", "t=T/2"),
    ("C_t075.csv", "t=3T/4"),
    ("C_t100.csv", "t=T"),
]


def as_float(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return math.nan


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"summary CSV not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rows_for(rows, case: str | None = None, n: int | None = None):
    result = rows
    if case is not None:
        result = [row for row in result if row["case"] == case]
    if n is not None:
        result = [row for row in result if int(float(row["N"])) == n]
    return result


def final_rows(rows):
    grouped: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        key = (row["case"], int(float(row["N"])))
        if key not in grouped or as_float(row["time"]) > as_float(grouped[key]["time"]):
            grouped[key] = row
    return list(grouped.values())


def read_field(path: Path):
    points = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            points.append(
                (
                    int(row["i"]),
                    int(row["j"]),
                    as_float(row["x"]),
                    as_float(row["y"]),
                    as_float(row["C"]),
                )
            )
    if not points:
        raise ValueError(f"empty snapshot: {path}")
    nx = max(point[0] for point in points) + 1
    ny = max(point[1] for point in points) + 1
    x = [[0.0 for _ in range(nx)] for _ in range(ny)]
    y = [[0.0 for _ in range(nx)] for _ in range(ny)]
    c = [[0.0 for _ in range(nx)] for _ in range(ny)]
    for i, j, xv, yv, cv in points:
        x[j][i] = xv
        y[j][i] = yv
        c[j][i] = cv
    return x, y, c


def contour(ax, field, **kwargs) -> None:
    x, y, c = field
    try:
        ax.contour(x, y, c, levels=[0.5], **kwargs)
    except Exception:
        ax.text(0.5, 0.5, "no C=0.5 contour", ha="center", va="center", fontsize=8)


def snapshot_dir(root: Path, case: str, n: int) -> Path:
    return root / case / f"N{n}" / "snapshots"


def save_case_snapshots(root: Path, out: Path, case: str, n: int) -> Path:
    plt = require_matplotlib()
    directory = snapshot_dir(root, case, n)
    fields = [(label, read_field(directory / name)) for name, label in SNAPSHOTS]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 6.0), dpi=170)
    flat = [ax for row in axes for ax in row]
    for ax, (label, field) in zip(flat[:5], fields):
        contour(ax, field, colors=["#111111"], linewidths=1.2)
        ax.set_title(label)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
    contour(flat[5], fields[0][1], colors=["#d62728"], linewidths=1.5)
    contour(flat[5], fields[-1][1], colors=["#111111"], linewidths=1.2)
    flat[5].set_title("initial vs final")
    flat[5].set_aspect("equal", adjustable="box")
    flat[5].set_xlim(0.0, 1.0)
    flat[5].set_ylim(0.0, 1.0)
    for ax in flat:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.tight_layout()
    path = out / f"{case}_contours_N{n}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def add_reference_slopes(ax, h, y) -> None:
    if len(h) < 2 or not y or y[0] <= 0.0:
        return
    x_ref = [h[0], h[-1]]
    for slope in (1.0, 2.0):
        ax.loglog(
            x_ref,
            [y[0] * (x / h[0]) ** slope for x in x_ref],
            linestyle="--",
            linewidth=1.0,
            label=f"h^{slope:g}",
        )


def save_l2_convergence(out: Path, rows, case: str) -> Path:
    plt = require_matplotlib()
    finals = sorted(
        final_rows(rows_for(rows, case=case)), key=lambda row: as_float(row["h"]), reverse=True
    )
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    if finals:
        h = [as_float(row["h"]) for row in finals]
        y = [max(abs(as_float(row["l2_error"])), 1.0e-300) for row in finals]
        ax.loglog(h, y, marker="o", label="final L2")
        add_reference_slopes(ax, h, y)
    ax.invert_xaxis()
    ax.set_xlabel("h")
    ax.set_ylabel("L2 error to initial")
    ax.set_title(f"{case} pure-advection convergence")
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(handles, labels, frameon=False)
    fig.tight_layout()
    path = out / f"{case}_l2_convergence.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def save_mass_error(out: Path, rows, case: str) -> Path:
    plt = require_matplotlib()
    finals = sorted(final_rows(rows_for(rows, case=case)), key=lambda row: int(float(row["N"])))
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    if finals:
        ax.semilogy(
            [int(float(row["N"])) for row in finals],
            [max(abs(as_float(row["mass_error_rel"])), 1.0e-300) for row in finals],
            marker="o",
        )
    ax.set_xlabel("N")
    ax.set_ylabel("relative mass error")
    ax.set_title(f"{case} mass conservation")
    fig.tight_layout()
    path = out / f"{case}_mass_error.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def save_minmax(out: Path, rows) -> Path:
    plt = require_matplotlib()
    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=160)
    for case in sorted({row["case"] for row in rows}):
        finals = sorted(
            final_rows(rows_for(rows, case=case)), key=lambda row: int(float(row["N"]))
        )
        if not finals:
            continue
        n = [int(float(row["N"])) for row in finals]
        ax.plot(n, [as_float(row["min_C"]) for row in finals], marker="o", label=f"{case} min")
        ax.plot(
            n,
            [as_float(row["max_C"]) for row in finals],
            marker="s",
            linestyle="--",
            label=f"{case} max",
        )
    ax.axhline(0.0, color="0.35", linewidth=0.9, linestyle=":")
    ax.axhline(1.0, color="0.35", linewidth=0.9, linestyle=":")
    ax.set_xlabel("N")
    ax.set_ylabel("C")
    ax.set_title("pure-advection overshoot/undershoot")
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(handles, labels, frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    path = out / "ch_pure_advection_minmax_C.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_summary(out: Path, rows) -> Path:
    lines = [
        "# CH Pure-Advection Benchmark Summary",
        "",
        "The benchmark solves `C_t + div(u C)=0` with conservative WENO5 phase fluxes.",
        "No Cahn-Hilliard diffusion, momentum solve, pressure projection, or clipping is used.",
        "",
        "| case | N | final L2 | final Linf | relative mass error | min(C) | max(C) | area error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(final_rows(rows), key=lambda item: (item["case"], int(float(item["N"])))):
        lines.append(
            f"| {row['case']} | {int(float(row['N']))} | "
            f"{as_float(row['l2_error']):.6e} | {as_float(row['linf_error']):.6e} | "
            f"{as_float(row['mass_error_rel']):.3e} | {as_float(row['min_C']):.6g} | "
            f"{as_float(row['max_C']):.6g} | {as_float(row['area_error_rel']):.3e} |"
        )
    path = out / "ch_pure_advection_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot CH pure-advection benchmark output")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        if not input_dir.is_absolute():
            input_dir = REPO_ROOT / input_dir
        if not output_dir.is_absolute():
            output_dir = REPO_ROOT / output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        rows = load_rows(input_dir / "ch_pure_advection_summary.csv")
        outputs: list[Path] = []
        for case in sorted({row["case"] for row in rows}):
            for n in sorted({int(float(row["N"])) for row in rows_for(rows, case=case)}):
                directory = snapshot_dir(input_dir, case, n)
                if all((directory / name).exists() for name, _ in SNAPSHOTS):
                    outputs.append(save_case_snapshots(input_dir, output_dir, case, n))
            outputs.append(save_l2_convergence(output_dir, rows, case))
            outputs.append(save_mass_error(output_dir, rows, case))
        outputs.append(save_minmax(output_dir, rows))
        outputs.append(write_summary(output_dir, rows))
        print("generated:")
        for path in outputs:
            print(f"  {path.relative_to(REPO_ROOT)}")
        return 0
    except Exception as exc:
        print(f"CH pure-advection plotting error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
