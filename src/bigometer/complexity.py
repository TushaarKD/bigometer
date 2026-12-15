"""Empirical Big-O curve fitting engine using Constrained OLS, difference ratios, and BIC."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class ComplexityClass(str, Enum):
    """Standard asymptotic complexity classes ordered from simplest to fastest-growing."""

    CONSTANT = "O(1)"
    LOGARITHMIC = "O(log n)"
    LINEAR = "O(n)"
    LINEARITHMIC = "O(n log n)"
    QUADRATIC = "O(n^2)"
    CUBIC = "O(n^3)"
    EXPONENTIAL = "O(2^n)"
    INDETERMINATE = "INDETERMINATE"


TIER_ORDER: dict[ComplexityClass, int] = {
    ComplexityClass.CONSTANT: 0,
    ComplexityClass.LOGARITHMIC: 1,
    ComplexityClass.LINEAR: 2,
    ComplexityClass.LINEARITHMIC: 3,
    ComplexityClass.QUADRATIC: 4,
    ComplexityClass.CUBIC: 5,
    ComplexityClass.EXPONENTIAL: 6,
    ComplexityClass.INDETERMINATE: 99,
}


@dataclass(frozen=True)
class FitResult:
    """Result of fitting measurements to a single complexity class."""

    complexity: ComplexityClass
    nrmse: float
    r_squared: float
    slope: float
    intercept: float
    bic: float = 0.0


def _basis_values(complexity: ComplexityClass, sizes: Sequence[int]) -> list[float] | None:
    """Compute basis function f(n) for each input size, or None if numerically unsafe."""
    try:
        if complexity == ComplexityClass.CONSTANT:
            return [1.0 for _ in sizes]
        if complexity == ComplexityClass.LOGARITHMIC:
            return [math.log2(max(n, 2)) for n in sizes]
        if complexity == ComplexityClass.LINEAR:
            return [float(n) for n in sizes]
        if complexity == ComplexityClass.LINEARITHMIC:
            return [float(n) * math.log2(max(n, 2)) for n in sizes]
        if complexity == ComplexityClass.QUADRATIC:
            return [float(n) ** 2 for n in sizes]
        if complexity == ComplexityClass.CUBIC:
            return [float(n) ** 3 for n in sizes]
        if complexity == ComplexityClass.EXPONENTIAL:
            if max(sizes) > 30:
                return None
            return [2.0 ** n for n in sizes]
    except OverflowError:
        return None
    return None


def _fit_ols(x: Sequence[float], y: Sequence[float]) -> tuple[float, float, float, float, float]:
    """
    Fit y = a * x + b with a >= 0, b >= 0 via Relative Weighted Least Squares
    (w_i = 1 / max(y_i, 0.10 * mean_y)^2) so neither small-n dips nor large-n spikes dominate.
    Returns (a, b, rel_rmse, r_squared, weighted_sse).
    """
    n = len(x)
    raw_mean_y = sum(y) / n
    floor_y = max(0.10 * abs(raw_mean_y), 1e-12)
    weights = [1.0 / (max(yi, floor_y) ** 2) for yi in y]

    sum_w = sum(weights)
    mean_x = sum(w * xi for w, xi in zip(weights, x)) / sum_w
    mean_y = sum(w * yi for w, yi in zip(weights, y)) / sum_w

    sxx = sum(w * ((xi - mean_x) ** 2) for w, xi in zip(weights, x))
    sxy = sum(w * (xi - mean_x) * (yi - mean_y) for w, xi, yi in zip(weights, x, y))

    if sxx == 0.0:
        a = 0.0
        b = max(0.0, mean_y)
    else:
        a = max(0.0, sxy / sxx)
        b = mean_y - a * mean_x
        if b < 0.0:
            # Physical cost intercept cannot be negative; re-fit through origin y = a * x.
            b = 0.0
            sum_wx2 = sum(w * xi * xi for w, xi in zip(weights, x))
            sum_wxy = sum(w * xi * yi for w, xi, yi in zip(weights, x, y))
            a = max(0.0, sum_wxy / sum_wx2) if sum_wx2 > 0.0 else 0.0

    preds = [a * xi + b for xi in x]
    weighted_sse = sum(w * ((yi - pi) ** 2) for w, yi, pi in zip(weights, y, preds))
    rel_rmse = math.sqrt(weighted_sse / n)

    # Keep standard unweighted R^2 as an interpretable goodness-of-fit metric.
    unweighted_sse = sum((yi - pi) ** 2 for yi, pi in zip(y, preds))
    unweighted_sst = sum((yi - raw_mean_y) ** 2 for yi in y)
    r_squared = 1.0 - (unweighted_sse / unweighted_sst) if unweighted_sst > 0.0 else 1.0
    return a, b, rel_rmse, r_squared, weighted_sse


def _is_effectively_constant(
    sizes: Sequence[int],
    values: Sequence[float],
    min_delta: float = 0.0,
) -> bool:
    """Detect flat or noise-dominated measurements that should be classified as O(1)."""
    max_val = max(values)
    if max_val <= 0.0:
        return True

    min_val = min(values)
    if min_delta > 0.0 and (max_val - min_val) < min_delta:
        return True

    mean_val = statistics.mean(values)
    if mean_val <= 0.0:
        return True

    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    if (stdev / mean_val) < 0.08:
        return True

    size_ratio = max(sizes) / max(min(sizes), 1)
    if size_ratio >= 4.0 and min_val > 0.0 and (max_val / min_val) < 1.25:
        return True

    return False


def compute_difference_ratios(sizes: Sequence[int], values: Sequence[float]) -> list[float]:
    """
    Compute baseline-canceling ratios (T(4n) - T(2n)) / (T(2n) - T(n))
    on valid geometric (n, 2n, 4n) triples above the noise floor.
    """
    value_by_n = dict(zip(sizes, values))
    mean_val = max(statistics.mean(values), 1e-12)
    noise_floor = mean_val * 0.01

    ratios: list[float] = []
    for n in sizes:
        if (2 * n) in value_by_n and (4 * n) in value_by_n:
            d1 = value_by_n[2 * n] - value_by_n[n]
            d2 = value_by_n[4 * n] - value_by_n[2 * n]
            if d1 > noise_floor and d2 > 0.0:
                ratios.append(d2 / d1)
    return ratios


def fit_complexity(
    sizes: Sequence[int],
    values: Sequence[float],
    include_exponential: bool = False,
    ambiguity_threshold: float = 0.15,
    min_delta: float = 0.0,
) -> tuple[FitResult, list[FitResult], ComplexityClass | None]:
    """
    Fit observed measurements against candidate Big-O classes.

    Returns (best_fit, sorted_fits, ambiguous_with).
    """
    if len(sizes) != len(values):
        raise ValueError("sizes and values must have the same length.")
    if len(sizes) < 3:
        raise ValueError("At least 3 distinct input sizes are required to estimate complexity.")

    n_pts = len(sizes)
    mean_y = statistics.mean(values)
    scale = mean_y if mean_y > 0.0 else 1.0

    candidates = [
        ComplexityClass.CONSTANT,
        ComplexityClass.LOGARITHMIC,
        ComplexityClass.LINEAR,
        ComplexityClass.LINEARITHMIC,
        ComplexityClass.QUADRATIC,
        ComplexityClass.CUBIC,
    ]
    if include_exponential:
        candidates.append(ComplexityClass.EXPONENTIAL)

    fits: list[FitResult] = []
    for cls in candidates:
        basis = _basis_values(cls, sizes)
        if basis is None:
            continue

        a, b, rel_rmse, r2, weighted_sse = _fit_ols(basis, values)
        if cls != ComplexityClass.CONSTANT and a <= 0.0:
            continue

        nrmse = rel_rmse
        k_params = 1 if cls == ComplexityClass.CONSTANT else 2
        norm_sse = max(weighted_sse, 1e-18)
        bic = n_pts * math.log(norm_sse / n_pts) + k_params * math.log(n_pts)

        fits.append(
            FitResult(
                complexity=cls,
                nrmse=nrmse,
                r_squared=r2,
                slope=a,
                intercept=b,
                bic=bic,
            )
        )

    if _is_effectively_constant(sizes, values, min_delta=min_delta):
        const_fit = next((f for f in fits if f.complexity == ComplexityClass.CONSTANT), None)
        if const_fit is not None:
            others = [f for f in fits if f.complexity != ComplexityClass.CONSTANT]
            others.sort(key=lambda f: f.nrmse)
            return const_fit, [const_fit, *others], None

    # Sort by Relative NRMSE + parsimony tie-breaker (3.0% per complexity tier).
    # Relative Weighted OLS (a >= 0, b >= 0) prevents a single noisy n_max point
    # from dominating the entire curve fit.
    fits.sort(key=lambda f: f.nrmse + TIER_ORDER[f.complexity] * 0.030)
    best = fits[0]

    # Check if top-2 fits fall within the ambiguity margin.
    ambiguous_with: ComplexityClass | None = None
    if len(fits) > 1:
        second = fits[1]
        if best.nrmse > 0.0 and abs(second.nrmse - best.nrmse) / max(best.nrmse, 1e-9) < ambiguity_threshold:
            ambiguous_with = second.complexity
        elif best.nrmse < 0.02 and second.nrmse < 0.02:
            ambiguous_with = second.complexity

    return best, fits, ambiguous_with
