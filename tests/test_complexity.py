"""Unit tests for bigometer.complexity curve fitting and difference ratios."""

import math
import pytest

from bigometer.complexity import ComplexityClass, compute_difference_ratios, fit_complexity


def test_constant_fit():
    sizes = [100, 200, 400, 800, 1600]
    values = [10.0, 10.1, 9.9, 10.2, 10.0]
    best, _, ambig = fit_complexity(sizes, values)
    assert best.complexity == ComplexityClass.CONSTANT
    assert ambig is None


def test_zero_values_fit_constant():
    sizes = [100, 200, 400, 800]
    values = [0.0, 0.0, 0.0, 0.0]
    best, _, _ = fit_complexity(sizes, values)
    assert best.complexity == ComplexityClass.CONSTANT


def test_logarithmic_fit():
    sizes = [10, 100, 1000, 10_000, 100_000]
    values = [2.0 * math.log2(n) + 5.0 for n in sizes]
    best, _, _ = fit_complexity(sizes, values)
    assert best.complexity == ComplexityClass.LOGARITHMIC


def test_linear_fit():
    sizes = [100, 500, 1000, 5000, 10_000]
    values = [0.003 * n + 1.5 for n in sizes]
    best, _, _ = fit_complexity(sizes, values)
    assert best.complexity == ComplexityClass.LINEAR


def test_linearithmic_fit():
    sizes = [100, 500, 1000, 5000, 10_000]
    values = [0.001 * n * math.log2(n) + 2.0 for n in sizes]
    best, _, _ = fit_complexity(sizes, values)
    assert best.complexity == ComplexityClass.LINEARITHMIC


def test_quadratic_fit():
    sizes = [50, 100, 200, 400, 800]
    values = [0.01 * (n ** 2) + 5.0 for n in sizes]
    best, _, _ = fit_complexity(sizes, values)
    assert best.complexity == ComplexityClass.QUADRATIC


def test_difference_ratios_cancel_constant_offset():
    sizes = [100, 200, 400, 800]
    values = [50.0 + 0.01 * n for n in sizes]
    ratios = compute_difference_ratios(sizes, values)
    assert len(ratios) == 2
    assert all(1.95 <= r <= 2.05 for r in ratios)


def test_requires_at_least_three_sizes():
    with pytest.raises(ValueError, match="At least 3"):
        fit_complexity([10, 20], [1.0, 2.0])


def test_relative_ols_resists_last_point_spike_quadratic():
    # Exact curve observed on macOS Python 3.12 CI where n=400 spiked slightly.
    sizes = [50, 100, 150, 250, 400]
    values = [0.0432, 0.1648, 0.3873, 1.1243, 4.2170]
    best, _, _ = fit_complexity(sizes, values)
    assert best.complexity == ComplexityClass.QUADRATIC


def test_relative_ols_resists_last_point_spike_linear():
    # Exact curve observed on macOS Python 3.9 CI for C sum().
    sizes = [500, 1000, 2000, 4000]
    values = [0.0027, 0.0052, 0.0104, 0.0255]
    best, _, _ = fit_complexity(sizes, values)
    assert best.complexity == ComplexityClass.LINEAR


def test_relative_ols_resists_small_n_fast_cache_dip_linearithmic():
    # Exact curve observed on Windows Python 3.13 CI for sorted() where n=1000 ran fast in L1 cache.
    sizes = [1000, 2000, 4000, 8000, 16000]
    values = [0.0211e-3, 0.1032e-3, 0.3002e-3, 0.6447e-3, 1.3904e-3]
    best, _, _ = fit_complexity(sizes, values)
    assert best.complexity == ComplexityClass.LINEARITHMIC
