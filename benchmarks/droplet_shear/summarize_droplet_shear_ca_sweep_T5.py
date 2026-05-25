#!/usr/bin/env python3
"""Summarize deformation peaks and local shear rates for the Ca sweep."""

from __future__ import annotations

import csv
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "benchmarks" / "droplet_shear"

CASES = [
    (
        "Ca0p35",
        0.35,
        ARTIFACT_ROOT
        / "re0p1_ca0p35_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected",
    ),
    (
        "Ca0p45",
        0.45,
        ARTIFACT_ROOT
        / "re0p1_ca0p45_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected",
    ),
    (
        "Ca0p55",
        0.55,
        ARTIFACT_ROOT
        / "re0p1_ca0p55_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected",
    ),
    (
        "Ca0p65",
        0.65,
        ARTIFACT_ROOT
        / "re0p1_ca0p65_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected",
    ),
]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows = list(csv.DictReader(path.open()))
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    return rows


def finite_pairs(rows: list[dict[str, str]], column: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for row in rows:
        try:
            value = float(row[column])
            time = float(row["time"])
        except (KeyError, ValueError):
            continue
        if math.isfinite(value):
            pairs.append((value, time))
    return pairs


def nearest_by_time(rows: list[dict[str, str]], time: float,
                    column: str) -> float:
    best_value = math.nan
    best_dt = math.inf
    for row in rows:
        try:
            row_time = float(row["time"])
            value = float(row[column])
        except (KeyError, ValueError):
            continue
        dt = abs(row_time - time)
        if dt < best_dt:
            best_dt = dt
            best_value = value
    return best_value


def summarize_case(label: str, ca: float, run_dir: Path) -> dict[str, str]:
    deformation_rows = read_rows(run_dir / "postprocess" / "taylor_deformation.csv")
    shear_rows = read_rows(run_dir / "postprocess" / "effective_shear_rate.csv")
    summary: dict[str, str] = {
        "case": label,
        "Ca": f"{ca:.17g}",
        "run_dir": str(run_dir),
    }
    for column in ("D_mask", "D_phase", "D_contour"):
        pairs = finite_pairs(deformation_rows, column)
        if not pairs:
            summary[f"{column}_peak"] = "nan"
            summary[f"{column}_peak_time"] = "nan"
            summary[f"{column}_final"] = "nan"
            summary[f"gamma_center_at_{column}_peak"] = "nan"
            continue
        peak_value, peak_time = max(pairs, key=lambda item: item[0])
        summary[f"{column}_peak"] = f"{peak_value:.17g}"
        summary[f"{column}_peak_time"] = f"{peak_time:.17g}"
        summary[f"{column}_final"] = f"{pairs[-1][0]:.17g}"
        summary[f"gamma_center_at_{column}_peak"] = (
            f"{nearest_by_time(shear_rows, peak_time, 'gamma_center'):.17g}"
        )
    summary["gamma_center_final"] = (
        f"{nearest_by_time(shear_rows, float(deformation_rows[-1]['time']), 'gamma_center'):.17g}"
    )
    summary["gamma_full_final"] = (
        f"{nearest_by_time(shear_rows, float(deformation_rows[-1]['time']), 'gamma_full'):.17g}"
    )
    return summary


def main() -> int:
    output_dir = ARTIFACT_ROOT / "ca_sweep_T5_postprocess"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [summarize_case(label, ca, run_dir) for label, ca, run_dir in CASES]
    fields = [
        "case",
        "Ca",
        "D_mask_peak",
        "D_mask_peak_time",
        "D_mask_final",
        "gamma_center_at_D_mask_peak",
        "D_phase_peak",
        "D_phase_peak_time",
        "D_phase_final",
        "gamma_center_at_D_phase_peak",
        "D_contour_peak",
        "D_contour_peak_time",
        "D_contour_final",
        "gamma_center_at_D_contour_peak",
        "gamma_center_final",
        "gamma_full_final",
        "run_dir",
    ]
    output_csv = output_dir / "ca_sweep_peak_summary.csv"
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {output_csv}")
    for row in rows:
        print(
            f"{row['case']}: Ca={row['Ca']}, "
            f"D_contour_peak={row['D_contour_peak']} "
            f"at t={row['D_contour_peak_time']}, "
            f"gamma_center_at_peak={row['gamma_center_at_D_contour_peak']}, "
            f"D_contour_final={row['D_contour_final']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
