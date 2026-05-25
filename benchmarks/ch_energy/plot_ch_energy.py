#!/usr/bin/env python3
"""Plot CH-only mass, energy, bounds, and KSP diagnostics."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from common.io import column, load_csv, require_columns  # noqa: E402
from common.plotting import require_matplotlib  # noqa: E402


DEFAULT_DIR = REPO_ROOT / "artifacts" / "benchmarks" / "ch_energy"
CASE_RE = re.compile(r"ch_energy_(?P<case>.+)_N(?P<N>\d+)\.csv$")


def label_for(path: Path) -> str:
    match = CASE_RE.match(path.name)
    if not match:
        return path.stem
    return f"{match.group('case')} N={match.group('N')}"


def load_cases(directory: Path):
    paths = sorted(directory.glob("ch_energy_*_N*.csv"))
    if not paths:
        raise FileNotFoundError(f"no ch_energy_*_N*.csv files found in {directory}")
    cases = []
    for path in paths:
        table = load_csv(path)
        require_columns(
            table,
            [
                "step",
                "time",
                "dt",
                "mass",
                "mass_error_abs",
                "mass_error_rel",
                "free_energy",
                "min_C",
                "max_C",
                "ch_ksp_reason",
                "ch_ksp_iterations",
                "ch_ksp_residual",
            ],
            path,
        )
        cases.append((label_for(path), table))
    return cases


def positive_abs(values):
    return [max(abs(float(value)), 1.0e-300) for value in values]


def save_mass_error(directory: Path, cases) -> Path:
    plt = require_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=160)
    for label, table in cases:
        ax.semilogy(column(table, "time"), positive_abs(column(table, "mass_error_rel")),
                   marker="o", markersize=3.2, linewidth=1.7, label=label)
    ax.set_xlabel("time")
    ax.set_ylabel("relative mass error")
    ax.set_title("CH-only mass conservation")
    ax.grid(True, which="both", alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = directory / "ch_mass_error.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def save_free_energy(directory: Path, cases) -> Path:
    plt = require_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=160)
    for label, table in cases:
        ax.plot(column(table, "time"), column(table, "free_energy"),
                marker="o", markersize=3.2, linewidth=1.7, label=label)
    ax.set_xlabel("time")
    ax.set_ylabel("free energy")
    ax.set_title("CH-only free-energy trend")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = directory / "ch_free_energy.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def save_minmax(directory: Path, cases) -> Path:
    plt = require_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=160)
    for label, table in cases:
        time = column(table, "time")
        ax.plot(time, column(table, "min_C"), linewidth=1.5, label=f"{label} min")
        ax.plot(time, column(table, "max_C"), linewidth=1.5, linestyle="--",
                label=f"{label} max")
    ax.set_xlabel("time")
    ax.set_ylabel("C")
    ax.set_title("CH-only C bounds")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    path = directory / "ch_minmax_C.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def save_ksp_iterations(directory: Path, cases) -> Path:
    plt = require_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=160)
    for label, table in cases:
        ax.plot(column(table, "time"), column(table, "ch_ksp_iterations"),
                marker="o", markersize=3.2, linewidth=1.7, label=label)
    ax.set_xlabel("time")
    ax.set_ylabel("CH KSP iterations")
    ax.set_title("CH-only solver iterations")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = directory / "ch_ksp_iterations.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def write_summary(directory: Path, cases) -> Path:
    lines = [
        "# CH Energy Benchmark Summary",
        "",
        "This benchmark runs CH-only relaxation with zero velocity.",
        "Free energy uses `W(C)=0.25*C^2*(1-C)^2` plus the discrete gradient term.",
        "",
        "| case | final relative mass error | E(0) | E(final) | min(C) | max(C) | final KSP iterations |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, table in cases:
        mass_error = column(table, "mass_error_rel")[-1]
        energy = column(table, "free_energy")
        min_c = column(table, "min_C")[-1]
        max_c = column(table, "max_C")[-1]
        iterations = column(table, "ch_ksp_iterations")[-1]
        lines.append(
            f"| {label} | {mass_error:.3e} | {energy[0]:.12e} | "
            f"{energy[-1]:.12e} | {min_c:.6g} | {max_c:.6g} | {int(iterations)} |"
        )
    path = directory / "ch_energy_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot CH-only benchmark output")
    parser.add_argument("--input-dir", default=str(DEFAULT_DIR), help="CSV directory")
    parser.add_argument("--output-dir", default=str(DEFAULT_DIR), help="figure directory")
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
        cases = load_cases(input_dir)
        outputs = [
            save_mass_error(output_dir, cases),
            save_free_energy(output_dir, cases),
            save_minmax(output_dir, cases),
            save_ksp_iterations(output_dir, cases),
            write_summary(output_dir, cases),
        ]
        print("generated:")
        for path in outputs:
            print(f"  {path.relative_to(REPO_ROOT)}")
        return 0
    except Exception as exc:
        print(f"CH energy plotting error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

