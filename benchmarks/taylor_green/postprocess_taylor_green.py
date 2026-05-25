#!/usr/bin/env python3
"""Postprocess Taylor-Green vortex convergence sweeps."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from common.convergence import observed_order  # noqa: E402
from common.io import column, load_csv, require_columns  # noqa: E402
from common.plotting import save_line_plot, try_matplotlib  # noqa: E402


DEFAULT_OUT = REPO_ROOT / "artifacts" / "benchmarks" / "taylor_green"
DEFAULT_SPACE = DEFAULT_OUT / "taylor_green_space.csv"
DEFAULT_TIME = DEFAULT_OUT / "taylor_green_time.csv"
DEFAULT_TIME_SELF = DEFAULT_OUT / "taylor_green_time_self.csv"


REQUIRED_COLUMNS = [
    "N",
    "dt",
    "T",
    "actual_T",
    "steps",
    "velocity_l2",
    "velocity_relative_l2",
    "velocity_linf",
    "max_divergence",
]

SELF_REQUIRED_COLUMNS = [
    "N",
    "T",
    "Re",
    "level",
    "dt_coarse",
    "dt_fine",
    "actual_T_coarse",
    "actual_T_fine",
    "steps_coarse",
    "steps_fine",
    "difference_l2",
    "difference_relative_l2",
    "difference_linf",
    "order_l2",
    "order_relative_l2",
    "order_linf",
    "coarse_exact_relative_l2",
    "fine_exact_relative_l2",
    "coarse_max_divergence",
    "fine_max_divergence",
]


def positive(values):
    return [max(abs(float(value)), 1.0e-300) for value in values]


def rows(table):
    names = [
        "N",
        "dt",
        "T",
        "actual_T",
        "steps",
        "velocity_l2",
        "velocity_relative_l2",
        "velocity_linf",
        "max_divergence",
    ]
    cols = {name: column(table, name) for name in names}
    count = len(cols["N"])
    return [{name: cols[name][idx] for name in names} for idx in range(count)]


def self_rows(table):
    cols = {name: column(table, name) for name in SELF_REQUIRED_COLUMNS}
    count = len(cols["N"])
    return [
        {name: cols[name][idx] for name in SELF_REQUIRED_COLUMNS}
        for idx in range(count)
    ]


def pair_orders(items, x_name, err_name):
    result = []
    for coarse, fine in zip(items, items[1:]):
        coarse_x = float(coarse[x_name])
        fine_x = float(fine[x_name])
        if x_name == "N":
            ratio = fine_x / coarse_x
        else:
            ratio = coarse_x / fine_x
        result.append(
            {
                "coarse": coarse_x,
                "fine": fine_x,
                "order": observed_order(
                    float(coarse[err_name]),
                    float(fine[err_name]),
                    ratio,
                ),
            }
        )
    return result


def mean_finite(values):
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return float("nan")
    return sum(finite) / float(len(finite))


def save_space_plot(path: Path, space_rows) -> Path:
    h = [1.0 / float(row["N"]) for row in space_rows]
    rel = positive(row["velocity_relative_l2"] for row in space_rows)
    linf = positive(row["velocity_linf"] for row in space_rows)
    plt = try_matplotlib()
    if plt is None:
        return save_line_plot(
            path,
            h,
            [("relative L2", rel), ("Linf", linf)],
            title="Taylor-Green space convergence",
            xlabel="h = 1/N",
            ylabel="velocity error",
            yscale="log",
        )

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=160)
    ax.loglog(h, rel, marker="o", label="relative L2")
    ax.loglog(h, linf, marker="s", label="Linf")
    if h:
        anchor = rel[0]
        h0 = h[0]
        ax.loglog(h, [anchor * (x / h0) ** 2 for x in h], "--", label="h^2")
    ax.invert_xaxis()
    ax.set_xlabel("h = 1/N")
    ax.set_ylabel("velocity error")
    ax.set_title("Taylor-Green space convergence")
    ax.grid(True, which="both", alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def save_time_plot(path: Path, time_rows) -> Path:
    dt = [float(row["dt"]) for row in time_rows]
    rel = positive(row["velocity_relative_l2"] for row in time_rows)
    linf = positive(row["velocity_linf"] for row in time_rows)
    plt = try_matplotlib()
    if plt is None:
        return save_line_plot(
            path,
            dt,
            [("relative L2", rel), ("Linf", linf)],
            title="Taylor-Green time sweep",
            xlabel="dt",
            ylabel="velocity error",
            yscale="log",
        )

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=160)
    ax.loglog(dt, rel, marker="o", label="relative L2")
    ax.loglog(dt, linf, marker="s", label="Linf")
    if dt:
        anchor = rel[0]
        dt0 = dt[0]
        ax.loglog(dt, [anchor * (x / dt0) for x in dt], "--", label="dt")
        ax.loglog(dt, [anchor * (x / dt0) ** 2 for x in dt], ":", label="dt^2")
    ax.invert_xaxis()
    ax.set_xlabel("dt")
    ax.set_ylabel("velocity error")
    ax.set_title("Taylor-Green time sweep")
    ax.grid(True, which="both", alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def save_time_self_plot(path: Path, time_self_rows) -> Path:
    dt = [float(row["dt_coarse"]) for row in time_self_rows]
    rel = positive(row["difference_relative_l2"] for row in time_self_rows)
    linf = positive(row["difference_linf"] for row in time_self_rows)
    plt = try_matplotlib()
    if plt is None:
        return save_line_plot(
            path,
            dt,
            [("relative L2 difference", rel), ("Linf difference", linf)],
            title="Taylor-Green time self-convergence",
            xlabel="coarse dt",
            ylabel="velocity difference",
            yscale="log",
        )

    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=160)
    ax.loglog(dt, rel, marker="o", label="relative L2 difference")
    ax.loglog(dt, linf, marker="s", label="Linf difference")
    if dt:
        anchor = rel[0]
        dt0 = dt[0]
        ax.loglog(dt, [anchor * (x / dt0) for x in dt], "--", label="dt")
        ax.loglog(dt, [anchor * (x / dt0) ** 2 for x in dt], ":", label="dt^2")
    ax.invert_xaxis()
    ax.set_xlabel("coarse dt")
    ax.set_ylabel("velocity difference")
    ax.set_title("Taylor-Green time self-convergence")
    ax.grid(True, which="both", alpha=0.28, linewidth=0.6)
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def format_order(value) -> str:
    value = float(value)
    if not math.isfinite(value):
        return ""
    return f"{value:.3f}"


def write_summary(path: Path, space_rows, time_rows, time_self_rows) -> Path:
    space_l2_orders = pair_orders(space_rows, "N", "velocity_relative_l2")
    space_linf_orders = pair_orders(space_rows, "N", "velocity_linf")
    time_l2_orders = pair_orders(time_rows, "dt", "velocity_relative_l2")
    time_linf_orders = pair_orders(time_rows, "dt", "velocity_linf")

    lines = [
        "# Taylor-Green convergence summary",
        "",
        "## Space sweep",
        "",
        "| N | dt | T | rel L2 | Linf | max div |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in space_rows:
        lines.append(
            f"| {int(row['N'])} | {row['dt']:.6g} | {row['actual_T']:.6g} | "
            f"{row['velocity_relative_l2']:.6e} | {row['velocity_linf']:.6e} | "
            f"{row['max_divergence']:.3e} |"
        )
    lines.extend(
        [
            "",
            "| pair | rel L2 order | Linf order |",
            "|---|---:|---:|",
        ]
    )
    for idx, order in enumerate(space_l2_orders):
        linf_order = space_linf_orders[idx]["order"]
        lines.append(
            f"| {int(order['coarse'])} -> {int(order['fine'])} | "
            f"{order['order']:.3f} | {linf_order:.3f} |"
        )
    lines.append(
        f"| average | {mean_finite(o['order'] for o in space_l2_orders):.3f} | "
        f"{mean_finite(o['order'] for o in space_linf_orders):.3f} |"
    )

    lines.extend(
        [
            "",
            "## Time sweep",
            "",
            "| dt | N | T | rel L2 | Linf | max div |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in time_rows:
        lines.append(
            f"| {row['dt']:.6g} | {int(row['N'])} | {row['actual_T']:.6g} | "
            f"{row['velocity_relative_l2']:.6e} | {row['velocity_linf']:.6e} | "
            f"{row['max_divergence']:.3e} |"
        )
    lines.extend(
        [
            "",
            "| pair | rel L2 apparent order | Linf apparent order |",
            "|---|---:|---:|",
        ]
    )
    for idx, order in enumerate(time_l2_orders):
        linf_order = time_linf_orders[idx]["order"]
        lines.append(
            f"| {order['coarse']:.6g} -> {order['fine']:.6g} | "
            f"{order['order']:.3f} | {linf_order:.3f} |"
        )

    time_rel = [row["velocity_relative_l2"] for row in time_rows]
    if max(time_rel) / min(time_rel) < 1.05:
        lines.extend(
            [
                "",
                "Time sweep note: the error is essentially flat as dt is refined, so these "
                "apparent orders should not be interpreted as the temporal order. The run "
                "is dominated by the spatial/projection error floor at this grid and time.",
            ]
        )

    if time_self_rows:
        lines.extend(
            [
                "",
                "## Time self-convergence sweep",
                "",
                "| dt pair | N | T | rel L2 diff | Linf diff | rel L2 order | Linf order |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in time_self_rows:
            lines.append(
                f"| {row['dt_coarse']:.6g} -> {row['dt_fine']:.6g} | "
                f"{int(row['N'])} | {row['actual_T_fine']:.6g} | "
                f"{row['difference_relative_l2']:.6e} | "
                f"{row['difference_linf']:.6e} | "
                f"{format_order(row['order_relative_l2'])} | "
                f"{format_order(row['order_linf'])} |"
            )
        l2_orders = [
            row["order_relative_l2"]
            for row in time_self_rows
            if math.isfinite(float(row["order_relative_l2"]))
        ]
        linf_orders = [
            row["order_linf"]
            for row in time_self_rows
            if math.isfinite(float(row["order_linf"]))
        ]
        if l2_orders:
            lines.append(
                f"| average |  |  |  |  | {mean_finite(l2_orders):.3f} | "
                f"{mean_finite(linf_orders):.3f} |"
            )

    lines.extend(
        [
            "",
            "## Figures",
            "",
            "- artifacts/benchmarks/taylor_green/taylor_green_space_convergence.png",
            "- artifacts/benchmarks/taylor_green/taylor_green_time_sweep.png",
        ]
    )
    if time_self_rows:
        lines.append("- artifacts/benchmarks/taylor_green/taylor_green_time_self_convergence.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Postprocess Taylor-Green sweeps")
    parser.add_argument("--space-csv", default=str(DEFAULT_SPACE), help="space sweep CSV")
    parser.add_argument("--time-csv", default=str(DEFAULT_TIME), help="time sweep CSV")
    parser.add_argument(
        "--time-self-csv",
        default=str(DEFAULT_TIME_SELF),
        help="time self-convergence CSV",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT), help="artifact directory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        space_csv = Path(args.space_csv)
        time_csv = Path(args.time_csv)
        time_self_csv = Path(args.time_self_csv)
        output_dir = Path(args.output_dir)
        if not space_csv.is_absolute():
            space_csv = REPO_ROOT / space_csv
        if not time_csv.is_absolute():
            time_csv = REPO_ROOT / time_csv
        if not time_self_csv.is_absolute():
            time_self_csv = REPO_ROOT / time_self_csv
        if not output_dir.is_absolute():
            output_dir = REPO_ROOT / output_dir

        space_table = load_csv(space_csv)
        time_table = load_csv(time_csv)
        require_columns(space_table, REQUIRED_COLUMNS, space_csv)
        require_columns(time_table, REQUIRED_COLUMNS, time_csv)

        space_rows = sorted(rows(space_table), key=lambda row: row["N"])
        time_rows = sorted(rows(time_table), key=lambda row: row["dt"], reverse=True)
        time_self_data = []
        if time_self_csv.exists():
            time_self_table = load_csv(time_self_csv)
            require_columns(time_self_table, SELF_REQUIRED_COLUMNS, time_self_csv)
            time_self_data = sorted(
                self_rows(time_self_table),
                key=lambda row: row["dt_coarse"],
                reverse=True,
            )

        figures = [
            save_space_plot(output_dir / "taylor_green_space_convergence.png", space_rows),
            save_time_plot(output_dir / "taylor_green_time_sweep.png", time_rows),
        ]
        if time_self_data:
            figures.append(
                save_time_self_plot(
                    output_dir / "taylor_green_time_self_convergence.png",
                    time_self_data,
                )
            )
        summary = write_summary(
            output_dir / "taylor_green_convergence_summary.md",
            space_rows,
            time_rows,
            time_self_data,
        )

        print("generated:")
        for path in figures + [summary]:
            print(f"  {path.relative_to(REPO_ROOT)}")
        return 0
    except Exception as exc:
        print(f"Taylor-Green postprocessing error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
