#!/usr/bin/env python3
"""Plot convergence data from benchmark_operator_mms."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from common.io import column, load_csv, require_columns  # noqa: E402
from common.plotting import require_matplotlib  # noqa: E402


DEFAULT_CSV = (
    REPO_ROOT / "artifacts" / "benchmarks" / "operator_mms" / "operator_mms_errors.csv"
)
DEFAULT_OUT = REPO_ROOT / "artifacts" / "benchmarks" / "operator_mms"


def positive(values):
    return [max(abs(float(value)), 1.0e-300) for value in values]


def add_reference_slopes(ax, h, anchor, *, slopes=(1.0, 2.0)) -> None:
    if not h or anchor <= 0.0:
        return
    h0 = h[0]
    x_ref = [h[0], h[-1]]
    for slope in slopes:
        y_ref = [anchor * (x / h0) ** slope for x in x_ref]
        ax.plot(x_ref, y_ref, linestyle="--", linewidth=1.1, label=f"h^{slope:g}")


def save_error_plot(path: Path, table, suffix: str, ylabel: str) -> Path:
    plt = require_matplotlib()
    h = column(table, "h")
    series = [
        ("gradient", positive(column(table, f"grad_{suffix}"))),
        ("divergence", positive(column(table, f"div_{suffix}"))),
        ("laplacian", positive(column(table, f"lap_{suffix}"))),
        ("biharmonic", positive(column(table, f"biharm_{suffix}"))),
        ("average", positive(column(table, f"average_{suffix}"))),
        ("variable Poisson", positive(column(table, f"poisson_{suffix}"))),
    ]

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=160)
    for label, values in series:
        ax.loglog(h, values, marker="o", markersize=4.0, linewidth=1.8, label=label)
    anchor = series[0][1][0]
    add_reference_slopes(ax, h, anchor)
    ax.invert_xaxis()
    ax.set_xlabel("h")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Operator MMS convergence ({suffix})")
    ax.grid(True, which="both", alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def save_mat_apply_plot(path: Path, table) -> Path:
    plt = require_matplotlib()
    h = column(table, "h")
    l2 = positive(column(table, "mat_apply_l2"))
    linf = positive(column(table, "mat_apply_linf"))

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=160)
    ax.loglog(h, l2, marker="o", markersize=4.0, linewidth=1.8, label="L2")
    ax.loglog(h, linf, marker="s", markersize=4.0, linewidth=1.8, label="Linf")
    ax.axhline(1.0e-12, color="0.35", linestyle="--", linewidth=1.1, label="1e-12")
    ax.axhline(1.0e-10, color="0.55", linestyle=":", linewidth=1.1, label="1e-10")
    ax.invert_xaxis()
    ax.set_xlabel("h")
    ax.set_ylabel("MatMult - apply")
    ax.set_title("Variable Poisson matrix/apply consistency")
    ax.grid(True, which="both", alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def write_summary(path: Path, table) -> Path:
    lines = [
        "# Operator MMS Summary",
        "",
        "Manufactured fields:",
        "- `p(x,y) = sin(2*pi*x) cos(2*pi*y)`",
        "- `beta(x,y) = 1 + 0.25 sin(2*pi*x) sin(2*pi*y)`",
        "",
        "Observed L2 orders are computed between successive grid refinements.",
        "",
        "| N | grad | div | lap | biharm | average | poisson | mat/apply Linf |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    n_values = column(table, "N")
    for idx, n in enumerate(n_values):
        def value(name):
            data = column(table, name)
            val = data[idx]
            return "" if not math.isfinite(val) else f"{val:.6g}"

        lines.append(
            f"| {int(n)} | {value('grad_order')} | {value('div_order')} | "
            f"{value('lap_order')} | {value('biharm_order')} | "
            f"{value('average_order')} | {value('poisson_order')} | "
            f"{column(table, 'mat_apply_linf')[idx]:.3e} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot operator MMS benchmark data")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="operator_mms_errors.csv")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT), help="figure directory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        csv_path = Path(args.csv)
        output_dir = Path(args.output_dir)
        if not csv_path.is_absolute():
            csv_path = REPO_ROOT / csv_path
        if not output_dir.is_absolute():
            output_dir = REPO_ROOT / output_dir
        table = load_csv(csv_path)
        require_columns(
            table,
            [
                "N",
                "h",
                "grad_l2",
                "grad_linf",
                "div_l2",
                "div_linf",
                "lap_l2",
                "lap_linf",
                "biharm_l2",
                "biharm_linf",
                "average_l2",
                "average_linf",
                "poisson_l2",
                "poisson_linf",
                "mat_apply_l2",
                "mat_apply_linf",
            ],
            csv_path,
        )
        figures = [
            save_error_plot(
                output_dir / "operator_convergence_l2.png",
                table,
                "l2",
                "L2 error",
            ),
            save_error_plot(
                output_dir / "operator_convergence_linf.png",
                table,
                "linf",
                "Linf error",
            ),
            save_mat_apply_plot(output_dir / "mat_apply_consistency.png", table),
        ]
        summary = write_summary(output_dir / "operator_mms_summary.md", table)
        print("generated:")
        for path in figures + [summary]:
            print(f"  {path.relative_to(REPO_ROOT)}")
        return 0
    except Exception as exc:
        print(f"operator MMS plotting error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

