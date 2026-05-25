#!/usr/bin/env python3
"""Postprocess single-phase Poiseuille and Couette benchmark errors."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from common.plotting import apply_publication_style, save_line_plot, try_matplotlib

DEFAULT_ROOT = REPO_ROOT / "artifacts" / "benchmarks" / "single_phase"
DEFAULT_OUTPUT = DEFAULT_ROOT / "postprocess"


def parse_options(path: Path) -> dict[str, str]:
    options: dict[str, str] = {}
    tokens = path.read_text(encoding="utf-8").split()
    index = 0
    while index < len(tokens):
        key = tokens[index]
        if key.startswith("-") and index + 1 < len(tokens):
            options[key] = tokens[index + 1]
            index += 2
        else:
            index += 1
    return options


def option_float(options: dict[str, str], name: str, default: float) -> float:
    return float(options.get(name, default))


def option_int(options: dict[str, str], name: str, default: int) -> int:
    return int(float(options.get(name, default)))


def final_velocity_file(case_dir: Path) -> Path:
    files = sorted(case_dir.glob("velocity_*.csv"))
    if not files:
        raise FileNotFoundError(f"no velocity_*.csv files in {case_dir}")
    return files[-1]


def exact_velocity(case: str, options: dict[str, str], component: str, y: float) -> float:
    if component == "v":
        return 0.0
    ly = option_float(options, "-chns_Ly", 1.0)
    if case == "poiseuille":
        re = option_float(options, "-chns_Re", 1.0)
        force_x = option_float(options, "-chns_body_force_U", 0.0)
        return re * force_x * y * (ly - y) / 2.0
    if case == "couette":
        wall_u = option_float(options, "-chns_couette_wall_U", 0.0)
        return 2.0 * wall_u * (y / ly - 0.5)
    raise ValueError(f"unknown case type: {case}")


def compute_error(case_dir: Path, case: str) -> dict[str, float | int | str]:
    options_path = case_dir / "options.opts"
    options = parse_options(options_path)
    velocity_path = final_velocity_file(case_dir)
    nx = option_int(options, "-chns_nx", 0)
    ny = option_int(options, "-chns_ny", 0)
    lx = option_float(options, "-chns_Lx", 1.0)
    ly = option_float(options, "-chns_Ly", 1.0)
    h = min(lx / nx, ly / ny)

    error_sq_sum = 0.0
    exact_sq_sum = 0.0
    u_error_sq_sum = 0.0
    u_exact_sq_sum = 0.0
    v_error_sq_sum = 0.0
    max_error = 0.0
    u_max_error = 0.0
    v_max_abs = 0.0
    count = 0
    u_count = 0
    v_count = 0

    with velocity_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            component = row["component"]
            y = float(row["y"])
            value = float(row["value"])
            exact = exact_velocity(case, options, component, y)
            error = value - exact
            error_sq_sum += error * error
            exact_sq_sum += exact * exact
            max_error = max(max_error, abs(error))
            count += 1
            if component == "u":
                u_error_sq_sum += error * error
                u_exact_sq_sum += exact * exact
                u_max_error = max(u_max_error, abs(error))
                u_count += 1
            else:
                v_error_sq_sum += error * error
                v_max_abs = max(v_max_abs, abs(value))
                v_count += 1

    l2 = math.sqrt(error_sq_sum / count)
    rel_l2 = l2 / math.sqrt(exact_sq_sum / count)
    u_l2 = math.sqrt(u_error_sq_sum / u_count)
    u_rel_l2 = u_l2 / math.sqrt(u_exact_sq_sum / u_count)
    v_l2 = math.sqrt(v_error_sq_sum / v_count) if v_count else 0.0

    return {
        "case": case,
        "case_dir": case_dir.name,
        "N": nx,
        "h": h,
        "velocity_file": velocity_path.name,
        "l2": l2,
        "relative_l2": rel_l2,
        "linf": max_error,
        "u_l2": u_l2,
        "u_relative_l2": u_rel_l2,
        "u_linf": u_max_error,
        "v_l2": v_l2,
        "v_linf": v_max_abs,
    }


def observed_order(coarse: float, fine: float) -> float:
    if coarse <= 0.0 or fine <= 0.0:
        return float("nan")
    return math.log(coarse / fine) / math.log(2.0)


def add_orders(rows: list[dict[str, float | int | str]]) -> None:
    rows.sort(key=lambda row: int(row["N"]))
    for row in rows:
        row["relative_l2_order"] = ""
        row["linf_order"] = ""
        row["u_relative_l2_order"] = ""
        row["u_linf_order"] = ""
    for index in range(1, len(rows)):
        coarse = rows[index - 1]
        fine = rows[index]
        fine["relative_l2_order"] = observed_order(
            float(coarse["relative_l2"]), float(fine["relative_l2"])
        )
        fine["linf_order"] = observed_order(float(coarse["linf"]), float(fine["linf"]))
        fine["u_relative_l2_order"] = observed_order(
            float(coarse["u_relative_l2"]), float(fine["u_relative_l2"])
        )
        fine["u_linf_order"] = observed_order(
            float(coarse["u_linf"]), float(fine["u_linf"])
        )


def write_summary_csv(rows: list[dict[str, float | int | str]], output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "single_phase_errors.csv"
    fields = [
        "case",
        "case_dir",
        "N",
        "h",
        "velocity_file",
        "l2",
        "relative_l2",
        "relative_l2_order",
        "linf",
        "linf_order",
        "u_l2",
        "u_relative_l2",
        "u_relative_l2_order",
        "u_linf",
        "u_linf_order",
        "v_l2",
        "v_linf",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_plot(rows_by_case: dict[str, list[dict[str, float | int | str]]], output: Path) -> Path:
    path = output / "single_phase_convergence.png"

    def positive_plot_values(metric: str, rows: list[dict[str, float | int | str]]) -> list[float]:
        positives = [
            float(row[metric])
            for case_rows in rows_by_case.values()
            for row in case_rows
            if float(row[metric]) > 0.0
        ]
        floor = 0.2 * min(positives) if positives else 1.0e-16
        return [max(float(row[metric]), floor) for row in rows]

    plt = try_matplotlib()
    if plt is None:
        for metric, filename, ylabel in [
            ("u_relative_l2", "single_phase_relative_l2_convergence.png", "relative L2 error"),
            ("u_linf", "single_phase_linf_convergence.png", "Linf error"),
        ]:
            reference_rows = next(iter(rows_by_case.values()))
            log_h = [math.log10(float(row["h"])) for row in reference_rows]
            ref_h = [float(row["h"]) for row in reference_rows]
            ref_base = min(float(row[metric]) for row in reference_rows)
            series: list[tuple[str, list[float]]] = []
            for case, rows in rows_by_case.items():
                series.append((case, positive_plot_values(metric, rows)))
            series.append(("O(h^2)", [ref_base * (h / ref_h[-1]) ** 2 for h in ref_h]))
            save_line_plot(
                output / filename,
                log_h,
                series,
                title=f"Single-phase {ylabel} convergence",
                xlabel="log10(h)",
                ylabel=ylabel,
                yscale="log",
            )
        return output / "single_phase_relative_l2_convergence.png"

    apply_publication_style(plt)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=180)
    for axis, metric, ylabel in [
        (axes[0], "u_relative_l2", "relative L2 error"),
        (axes[1], "u_linf", "Linf error"),
    ]:
        for case, rows in rows_by_case.items():
            hs = [float(row["h"]) for row in rows]
            errors = positive_plot_values(metric, rows)
            axis.loglog(hs, errors, marker="o", label=case)
        reference_rows = next(iter(rows_by_case.values()))
        ref_h = [float(row["h"]) for row in reference_rows]
        ref_base = min(float(row[metric]) for row in reference_rows)
        ref = [ref_base * (h / ref_h[-1]) ** 2 for h in ref_h]
        axis.loglog(ref_h, ref, linestyle="--", color="0.35", label="O(h^2)")
        axis.set_xlabel("h")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", linestyle=":", linewidth=0.7)
        axis.invert_xaxis()
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def write_markdown(rows_by_case: dict[str, list[dict[str, float | int | str]]], output: Path) -> Path:
    path = output / "single_phase_summary.md"
    lines = ["# Single-Phase Accuracy Summary", ""]

    def order_text(value: float | int | str) -> str:
        if value == "":
            return ""
        number = float(value)
        return f"{number:.3f}" if math.isfinite(number) else ""

    for case, rows in rows_by_case.items():
        lines += [
            f"## {case.capitalize()}",
            "",
            "| N | h | u rel L2 | order | u Linf | order | v Linf |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| {row['N']} | {float(row['h']):.6g} | "
                f"{float(row['u_relative_l2']):.6e} | {order_text(row['u_relative_l2_order'])} | "
                f"{float(row['u_linf']):.6e} | {order_text(row['u_linf_order'])} | "
                f"{float(row['v_linf']):.6e} |"
            )
        lines.append("")
    lines += [
        "Note: Couette is an exactly preserved linear profile in the solver tests; "
        "these postprocessed errors are limited by the precision of CSV field output. "
        "Zero errors are clipped to a small positive floor in log-scale plots only.",
        "",
    ]
    lines += [
        "## Outputs",
        "",
        "- `single_phase_errors.csv`",
        "- `single_phase_convergence.png`",
        "- `single_phase_relative_l2_convergence.png`",
        "- `single_phase_linf_convergence.png`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Postprocess single-phase Poiseuille and Couette benchmark errors"
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    cases = {
        "poiseuille": ["poiseuille_N032", "poiseuille_N064", "poiseuille_N128"],
        "couette": ["couette_N032", "couette_N064", "couette_N128"],
    }
    rows_by_case: dict[str, list[dict[str, float | int | str]]] = {}
    all_rows: list[dict[str, float | int | str]] = []
    for case, names in cases.items():
        rows = [compute_error(args.root / name, case) for name in names]
        add_orders(rows)
        rows_by_case[case] = rows
        all_rows.extend(rows)

    csv_path = write_summary_csv(all_rows, args.output)
    plot_path = save_plot(rows_by_case, args.output)
    md_path = write_markdown(rows_by_case, args.output)
    print(f"wrote {csv_path}")
    print(f"wrote {plot_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
