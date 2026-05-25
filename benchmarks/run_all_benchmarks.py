#!/usr/bin/env python3
"""Run lightweight CHNS benchmark workflows and create PNG diagnostics."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List

from common.io import column, load_csv, require_columns
from common.plotting import save_diagnostics_text, save_line_plot


REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = REPO_ROOT / "artifacts" / "benchmarks"


def find_solver(path: str | None) -> Path:
    if path:
        solver = Path(path)
        if not solver.is_absolute():
            solver = REPO_ROOT / solver
    else:
        solver = REPO_ROOT / "build" / "ding2007_solver"
    if not solver.exists():
        raise FileNotFoundError(
            f"solver binary not found: {solver}. Build first or pass --solver."
        )
    if not solver.is_file():
        raise FileNotFoundError(f"solver path is not a file: {solver}")
    return solver


def find_operator_mms_binary(path: str | None) -> Path:
    if path:
        binary = Path(path)
        if not binary.is_absolute():
            binary = REPO_ROOT / binary
    else:
        binary = REPO_ROOT / "build" / "benchmarks" / "benchmark_operator_mms"
    if not binary.exists():
        raise FileNotFoundError(
            f"operator MMS binary not found: {binary}. Build target "
            "benchmark_operator_mms first or pass --operator-mms-binary."
        )
    if not binary.is_file():
        raise FileNotFoundError(f"operator MMS path is not a file: {binary}")
    return binary


def find_ch_energy_binary(path: str | None) -> Path:
    if path:
        binary = Path(path)
        if not binary.is_absolute():
            binary = REPO_ROOT / binary
    else:
        binary = REPO_ROOT / "build" / "benchmarks" / "benchmark_ch_energy"
    if not binary.exists():
        raise FileNotFoundError(
            f"CH energy binary not found: {binary}. Build target "
            "benchmark_ch_energy first or pass --ch-energy-binary."
        )
    if not binary.is_file():
        raise FileNotFoundError(f"CH energy path is not a file: {binary}")
    return binary


def find_ch_pure_advection_binary(path: str | None) -> Path:
    if path:
        binary = Path(path)
        if not binary.is_absolute():
            binary = REPO_ROOT / binary
    else:
        binary = REPO_ROOT / "build" / "benchmarks" / "benchmark_ch_pure_advection"
    if not binary.exists():
        raise FileNotFoundError(
            f"CH pure-advection binary not found: {binary}. Build target "
            "benchmark_ch_pure_advection first or pass --ch-pure-advection-binary."
        )
    if not binary.is_file():
        raise FileNotFoundError(f"CH pure-advection path is not a file: {binary}")
    return binary


def run_command(command: list[str], cwd: Path) -> None:
    print("running:", " ".join(command))
    completed = subprocess.run(command, cwd=str(cwd), text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed with exit code {completed.returncode}")


def postprocess_smoke(case_dir: Path) -> list[Path]:
    diagnostics_path = case_dir / "diagnostics.csv"
    diagnostics = load_csv(diagnostics_path)
    require_columns(
        diagnostics,
        [
            "step",
            "time",
            "mass_error",
            "max_div_before_projection",
            "max_div_after_projection",
            "ch_iterations",
            "momentum_iterations",
            "projection_iterations",
            "ch_residual",
            "momentum_residual",
            "projection_residual",
        ],
        diagnostics_path,
    )

    step = column(diagnostics, "step")
    floor = 1.0e-300
    mass_error = [max(abs(v), floor) for v in column(diagnostics, "mass_error")]
    div_before = [max(abs(v), floor) for v in column(diagnostics, "max_div_before_projection")]
    div_after = [max(abs(v), floor) for v in column(diagnostics, "max_div_after_projection")]
    ch_residual = [max(abs(v), floor) for v in column(diagnostics, "ch_residual")]
    momentum_residual = [max(abs(v), floor) for v in column(diagnostics, "momentum_residual")]
    projection_residual = [max(abs(v), floor) for v in column(diagnostics, "projection_residual")]
    figures = [
        save_line_plot(
            case_dir / "smoke_mass.png",
            step,
            [("mass error", mass_error)],
            title="Smoke benchmark mass conservation",
            ylabel="|mass error|",
            yscale="log",
        ),
        save_line_plot(
            case_dir / "smoke_divergence.png",
            step,
            [
                ("before projection", div_before),
                ("after projection", div_after),
            ],
            title="Smoke benchmark projection divergence",
            ylabel="max |div u|",
            yscale="log",
        ),
        save_line_plot(
            case_dir / "smoke_ksp.png",
            step,
            [
                ("CH iterations", column(diagnostics, "ch_iterations")),
                ("momentum iterations", column(diagnostics, "momentum_iterations")),
                ("projection iterations", column(diagnostics, "projection_iterations")),
            ],
            title="Smoke benchmark KSP iterations",
            ylabel="iterations",
        ),
        save_line_plot(
            case_dir / "smoke_ksp_residual.png",
            step,
            [
                ("CH residual", ch_residual),
                ("momentum residual", momentum_residual),
                ("projection residual", projection_residual),
            ],
            title="Smoke benchmark KSP residuals",
            ylabel="residual norm",
            yscale="log",
        ),
    ]

    summary = [
        "smoke benchmark",
        f"steps: {int(step[-1]) if step else 0}",
        f"final mass_error: {column(diagnostics, 'mass_error')[-1]:.16e}",
        "purpose: infrastructure smoke test, not a physics validation case",
    ]
    save_diagnostics_text(case_dir / "smoke_summary.txt", summary)
    return figures


def run_smoke(solver: Path, case_dir: Path, no_run: bool) -> list[Path]:
    case_dir.mkdir(parents=True, exist_ok=True)
    if not no_run:
        command = [
            str(solver),
            "-chns_nx",
            "8",
            "-chns_ny",
            "8",
            "-chns_steps",
            "2",
            "-chns_dt",
            "1e-4",
            "-chns_Re",
            "10",
            "-chns_Pe",
            "20",
            "-chns_Cn",
            "0.03",
            "-chns_initial",
            "smooth",
            "-chns_initial_amplitude",
            "0.02",
            "-chns_velocity",
            "zero",
            "-chns_surface_tension",
            "false",
            "-chns_body_force",
            "false",
            "-chns_output_interval",
            "1",
            "-chns_output_dir",
            str(case_dir),
            "-chns_output_format",
            "csv",
            "-chns_write_vtk",
            "false",
            "-chns_print_timestep",
            "false",
        ]
        run_command(command, REPO_ROOT)
    return postprocess_smoke(case_dir)


def run_operator_mms(binary: Path, case_dir: Path, no_run: bool) -> list[Path]:
    case_dir.mkdir(parents=True, exist_ok=True)
    csv_path = case_dir / "operator_mms_errors.csv"
    if not no_run:
        command = [str(binary), "-output", str(csv_path)]
        run_command(command, REPO_ROOT)
    plot_script = REPO_ROOT / "benchmarks" / "operator_mms" / "plot_operator_mms.py"
    run_command(
        [
            sys.executable,
            str(plot_script),
            "--csv",
            str(csv_path),
            "--output-dir",
            str(case_dir),
        ],
        REPO_ROOT,
    )
    return [
        case_dir / "operator_convergence_l2.png",
        case_dir / "operator_convergence_linf.png",
        case_dir / "mat_apply_consistency.png",
    ]


def run_ch_energy(binary: Path, case_dir: Path, no_run: bool) -> list[Path]:
    case_dir.mkdir(parents=True, exist_ok=True)
    if not no_run:
        command = [str(binary), "-output_dir", str(case_dir)]
        run_command(command, REPO_ROOT)
    plot_script = REPO_ROOT / "benchmarks" / "ch_energy" / "plot_ch_energy.py"
    run_command(
        [
            sys.executable,
            str(plot_script),
            "--input-dir",
            str(case_dir),
            "--output-dir",
            str(case_dir),
        ],
        REPO_ROOT,
    )
    return [
        case_dir / "ch_mass_error.png",
        case_dir / "ch_free_energy.png",
        case_dir / "ch_minmax_C.png",
        case_dir / "ch_ksp_iterations.png",
    ]


def run_ch_pure_advection(binary: Path, case_dir: Path, no_run: bool) -> list[Path]:
    case_dir.mkdir(parents=True, exist_ok=True)
    if not no_run:
        command = [
            str(binary),
            "-output_dir",
            str(case_dir),
            "-case",
            "all",
            "-N",
            "64,128",
            "-Cn",
            "0.03",
            "-cfl",
            "0.2",
            "-vortex_T",
            "4",
        ]
        run_command(command, REPO_ROOT)
    plot_script = REPO_ROOT / "benchmarks" / "ch_pure_advection" / "plot_ch_pure_advection.py"
    run_command(
        [
            sys.executable,
            str(plot_script),
            "--input-dir",
            str(case_dir),
            "--output-dir",
            str(case_dir / "figures"),
        ],
        REPO_ROOT,
    )
    return [
        case_dir / "figures" / "translation_l2_convergence.png",
        case_dir / "figures" / "vortex_l2_convergence.png",
        case_dir / "figures" / "zalesak_l2_convergence.png",
        case_dir / "figures" / "ch_pure_advection_minmax_C.png",
    ]


CaseRunner = Callable[[Path, Path, bool], List[Path]]


CASES: Dict[str, CaseRunner] = {
    "ch_energy": run_ch_energy,
    "ch_pure_advection": run_ch_pure_advection,
    "operator_mms": run_operator_mms,
    "smoke": run_smoke,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run lightweight CHNS benchmarks and generate PNG figures."
    )
    parser.add_argument("--solver", help="path to ding2007_solver")
    parser.add_argument(
        "--operator-mms-binary",
        help="path to build/benchmarks/benchmark_operator_mms",
    )
    parser.add_argument(
        "--ch-energy-binary",
        help="path to build/benchmarks/benchmark_ch_energy",
    )
    parser.add_argument(
        "--ch-pure-advection-binary",
        help="path to build/benchmarks/benchmark_ch_pure_advection",
    )
    parser.add_argument(
        "--case",
        choices=sorted(CASES),
        help="run only one benchmark case; default runs all lightweight cases",
    )
    parser.add_argument(
        "--no-run",
        action="store_true",
        help="skip solver execution and postprocess existing artifacts",
    )
    parser.add_argument(
        "--artifact-root",
        default=str(ARTIFACT_ROOT),
        help="directory for benchmark outputs",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        solver = Path("")
        operator_mms_binary = Path("")
        ch_energy_binary = Path("")
        ch_pure_advection_binary = Path("")
        selected = [args.case] if args.case else sorted(CASES)
        if not args.no_run and "smoke" in selected:
            solver = find_solver(args.solver)
        if not args.no_run and "operator_mms" in selected:
            operator_mms_binary = find_operator_mms_binary(args.operator_mms_binary)
        if not args.no_run and "ch_energy" in selected:
            ch_energy_binary = find_ch_energy_binary(args.ch_energy_binary)
        if not args.no_run and "ch_pure_advection" in selected:
            ch_pure_advection_binary = find_ch_pure_advection_binary(
                args.ch_pure_advection_binary
            )
        artifact_root = Path(args.artifact_root)
        if not artifact_root.is_absolute():
            artifact_root = REPO_ROOT / artifact_root
        generated: list[Path] = []
        for case_name in selected:
            print(f"== benchmark: {case_name} ==")
            if case_name == "operator_mms":
                binary = operator_mms_binary
            elif case_name == "ch_energy":
                binary = ch_energy_binary
            elif case_name == "ch_pure_advection":
                binary = ch_pure_advection_binary
            else:
                binary = solver
            generated.extend(CASES[case_name](binary, artifact_root / case_name, args.no_run))
        print("generated figures:")
        for path in generated:
            print(f"  {path.relative_to(REPO_ROOT)}")
        return 0
    except Exception as exc:
        print(f"benchmark runner error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
