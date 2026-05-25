#!/usr/bin/env python3
"""Summarize Taylor deformation peaks for the droplet-shear Pe sweep."""

from __future__ import annotations

import csv
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "benchmarks" / "droplet_shear"

CASES = [
    (
        "Pe2overCn",
        91.42857142857143,
        ARTIFACT_ROOT
        / "re0p1_ca0p45_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe91p4286_T5_STcorrected",
    ),
    (
        "Pe4overCn",
        182.85714285714286,
        ARTIFACT_ROOT
        / "re0p1_ca0p45_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe182p8571_T5_STcorrected",
    ),
    (
        "Pe8overCn",
        365.7142857142857,
        ARTIFACT_ROOT
        / "re0p1_ca0p45_alpha1_lambda1_H4R0_N128_Cn0p021875_Pe365p7143_T5_STcorrected",
    ),
]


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


def summarize_case(label: str, pe: float, run_dir: Path) -> dict[str, str]:
    csv_path = run_dir / "postprocess" / "taylor_deformation.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"missing {csv_path}; run postprocess_droplet_shear_pe_sweep_T5.sh first"
        )
    rows = list(csv.DictReader(csv_path.open()))
    if not rows:
        raise RuntimeError(f"empty deformation CSV: {csv_path}")

    summary: dict[str, str] = {
        "case": label,
        "Pe": f"{pe:.17g}",
        "run_dir": str(run_dir),
    }
    for column in ("D_mask", "D_phase", "D_contour"):
        pairs = finite_pairs(rows, column)
        if not pairs:
            summary[f"{column}_peak"] = "nan"
            summary[f"{column}_peak_time"] = "nan"
            summary[f"{column}_final"] = "nan"
            continue
        peak_value, peak_time = max(pairs, key=lambda item: item[0])
        summary[f"{column}_peak"] = f"{peak_value:.17g}"
        summary[f"{column}_peak_time"] = f"{peak_time:.17g}"
        summary[f"{column}_final"] = f"{pairs[-1][0]:.17g}"
    return summary


def main() -> int:
    output_dir = ARTIFACT_ROOT / "pe_sweep_T5_postprocess"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [summarize_case(label, pe, run_dir) for label, pe, run_dir in CASES]
    fields = [
        "case",
        "Pe",
        "D_mask_peak",
        "D_mask_peak_time",
        "D_mask_final",
        "D_phase_peak",
        "D_phase_peak_time",
        "D_phase_final",
        "D_contour_peak",
        "D_contour_peak_time",
        "D_contour_final",
        "run_dir",
    ]
    output_csv = output_dir / "pe_sweep_peak_summary.csv"
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {output_csv}")
    for row in rows:
        print(
            f"{row['case']}: Pe={row['Pe']}, "
            f"D_contour_peak={row['D_contour_peak']} "
            f"at t={row['D_contour_peak_time']}, "
            f"D_contour_final={row['D_contour_final']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
