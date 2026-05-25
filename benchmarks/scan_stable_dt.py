#!/usr/bin/env python3
"""Short-run fixed-dt stability scanner for ding2007_solver cases."""

from __future__ import annotations

import argparse
import csv
import math
import shlex
import subprocess
import sys
from pathlib import Path


def read_opts(path: Path) -> list[str]:
    tokens: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        tokens.extend(shlex.split(stripped))
    return tokens


def option_value(tokens: list[str], name: str) -> str | None:
    value: str | None = None
    i = 0
    while i < len(tokens):
        if tokens[i] == name and i + 1 < len(tokens):
            value = tokens[i + 1]
            i += 2
        else:
            i += 1
    return value


def parse_float_list(text: str) -> list[float]:
    values: list[float] = []
    for part in text.replace(",", " ").split():
        value = float(part)
        if not math.isfinite(value) or value <= 0.0:
            raise argparse.ArgumentTypeError("dt/factor values must be positive and finite")
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("expected at least one value")
    return values


def load_last_diagnostic(path: Path) -> dict[str, float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("diagnostics.csv has no data rows")
    result: dict[str, float] = {}
    for key, value in rows[-1].items():
        try:
            result[key] = float(value)
        except (TypeError, ValueError):
            pass
    return result


def is_finite_row(row: dict[str, float]) -> bool:
    return all(math.isfinite(value) for value in row.values())


def run_case(
    solver: Path,
    base_tokens: list[str],
    dt: float,
    steps: int,
    output_dir: Path,
    timeout: float | None,
) -> tuple[bool, str, dict[str, float] | None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"
    command = [
        str(solver),
        *base_tokens,
        "-chns_dt",
        f"{dt:.17g}",
        "-chns_steps",
        str(steps),
        "-chns_output_interval",
        str(max(steps, 1)),
        "-chns_output_dir",
        str(output_dir),
        "-chns_output_format",
        "csv",
        "-chns_write_vtk",
        "false",
        "-chns_restart_write_interval",
        "0",
        "-chns_print_timestep",
        "false",
        "-chns_adaptive_dt",
        "false",
    ]
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
    if completed.returncode != 0:
        return False, f"solver failed with exit code {completed.returncode}", None

    diagnostics = output_dir / "diagnostics.csv"
    if not diagnostics.exists():
        return False, "diagnostics.csv was not written", None
    try:
        row = load_last_diagnostic(diagnostics)
    except Exception as exc:  # noqa: BLE001 - report parser failure as a scan result
        return False, str(exc), None
    if not is_finite_row(row):
        return False, "diagnostics contains non-finite values", row
    return True, "ok", row


def classify(
    ok: bool,
    reason: str,
    row: dict[str, float] | None,
    min_c: float,
    max_c: float,
    max_div: float,
) -> tuple[bool, str]:
    if not ok:
        return False, reason
    assert row is not None
    cmin = row.get("min_C", math.nan)
    cmax = row.get("max_C", math.nan)
    div = abs(row.get("max_div_after_projection", math.nan))
    if cmin < min_c:
        return False, f"min_C={cmin:.6g} < {min_c:.6g}"
    if cmax > max_c:
        return False, f"max_C={cmax:.6g} > {max_c:.6g}"
    if div > max_div:
        return False, f"max_div_after_projection={div:.6g} > {max_div:.6g}"
    return True, "stable"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a short fixed-dt scan for a ding2007_solver .opts case and "
            "report the largest candidate dt that passes simple stability checks."
        )
    )
    parser.add_argument("opts", type=Path, help="case .opts file")
    parser.add_argument(
        "--solver",
        type=Path,
        default=Path("build/ding2007_solver"),
        help="path to ding2007_solver",
    )
    parser.add_argument("--steps", type=int, default=20, help="short-run step count")
    parser.add_argument(
        "--dt-list",
        type=parse_float_list,
        help="explicit candidate dt values, comma or space separated",
    )
    parser.add_argument(
        "--factors",
        type=parse_float_list,
        default=parse_float_list("0.25,0.5,1,2,4"),
        help="candidate factors applied to the opts file -chns_dt",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/dt_scan"),
        help="directory for trial outputs",
    )
    parser.add_argument(
        "--min-c",
        type=float,
        default=-0.05,
        help="minimum allowed final min_C",
    )
    parser.add_argument(
        "--max-c",
        type=float,
        default=1.05,
        help="maximum allowed final max_C",
    )
    parser.add_argument(
        "--max-div",
        type=float,
        default=1.0e-6,
        help="maximum allowed final projection divergence",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="per-trial timeout in seconds",
    )
    args = parser.parse_args()

    if args.steps <= 0:
        parser.error("--steps must be positive")
    if not args.opts.exists():
        parser.error(f"opts file does not exist: {args.opts}")
    if not args.solver.exists():
        parser.error(f"solver does not exist: {args.solver}")

    base_tokens = read_opts(args.opts)
    if args.dt_list is None:
        base_dt_text = option_value(base_tokens, "-chns_dt")
        if base_dt_text is None:
            parser.error("opts file has no -chns_dt; pass --dt-list")
        base_dt = float(base_dt_text)
        candidates = [base_dt * factor for factor in args.factors]
    else:
        candidates = args.dt_list
    candidates = sorted(set(candidates))

    case_name = args.opts.stem
    stable: list[float] = []
    print("dt,status,reason,final_time,min_C,max_C,max_div_after_projection,mass_error,output_dir")
    for dt in candidates:
        trial_dir = args.output_root / case_name / f"dt_{dt:.6g}".replace(".", "p")
        try:
            ok, reason, row = run_case(
                args.solver, base_tokens, dt, args.steps, trial_dir, args.timeout
            )
        except subprocess.TimeoutExpired:
            ok, reason, row = False, "timeout", None
        accepted, status = classify(ok, reason, row, args.min_c, args.max_c, args.max_div)
        if accepted:
            stable.append(dt)
        final_time = row.get("time", math.nan) if row else math.nan
        min_c = row.get("min_C", math.nan) if row else math.nan
        max_c = row.get("max_C", math.nan) if row else math.nan
        div = row.get("max_div_after_projection", math.nan) if row else math.nan
        mass_error = row.get("mass_error", math.nan) if row else math.nan
        print(
            f"{dt:.17g},{status},{reason},{final_time:.17g},"
            f"{min_c:.17g},{max_c:.17g},{div:.17g},{mass_error:.17g},{trial_dir}"
        )

    if stable:
        print(f"recommended_dt,{max(stable):.17g}")
        return 0
    print("recommended_dt,none")
    return 2


if __name__ == "__main__":
    sys.exit(main())
