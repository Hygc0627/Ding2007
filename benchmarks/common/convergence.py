"""Error norms and observed convergence rates for benchmark postprocessing."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence


def _to_list(values: Iterable[float]) -> list[float]:
    return [float(value) for value in values]


def error_norms(reference: Sequence[float], approximate: Sequence[float],
                weights: Optional[Sequence[float]] = None) -> dict[str, float]:
    """Compute L1, L2, and Linf norms of approximate-reference."""

    ref = _to_list(reference)
    approx = _to_list(approximate)
    if len(ref) != len(approx):
        raise ValueError("reference and approximate arrays must have the same length")
    if not ref:
        raise ValueError("cannot compute norms of an empty array")

    errors = [a - r for a, r in zip(approx, ref)]
    if weights is None:
        inv_n = 1.0 / float(len(errors))
        l1 = sum(abs(e) for e in errors) * inv_n
        l2 = math.sqrt(sum(e * e for e in errors) * inv_n)
    else:
        w = _to_list(weights)
        if len(w) != len(errors):
            raise ValueError("weights must have the same length as input arrays")
        total = sum(w)
        if total <= 0.0:
            raise ValueError("sum of weights must be positive")
        l1 = sum(abs(e) * wi for e, wi in zip(errors, w)) / total
        l2 = math.sqrt(sum(e * e * wi for e, wi in zip(errors, w)) / total)
    linf = max(abs(e) for e in errors)
    return {"L1": l1, "L2": l2, "Linf": linf}


def observed_order(coarse_error: float, fine_error: float,
                   refinement_ratio: float = 2.0) -> float:
    """Return log(ec/ef)/log(r), or NaN if the inputs are not usable."""

    if coarse_error <= 0.0 or fine_error <= 0.0 or refinement_ratio <= 1.0:
        return float("nan")
    return math.log(coarse_error / fine_error) / math.log(refinement_ratio)

