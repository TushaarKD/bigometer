"""Ground-Truth Calibration Suite verifying empirical fits on known Python primitives."""

import bisect

import bigometer
from bigometer.complexity import TIER_ORDER, ComplexityClass


def _dict_lookup(pair: tuple[dict[int, int], int]) -> int:
    d, target = pair
    return d.get(target, -1)


def _dict_gen(n: int) -> tuple[dict[int, int], int]:
    return ({i: i for i in range(n)}, n // 2)


def _bisect_search(pair: tuple[list[int], int]) -> int:
    arr, target = pair
    return bisect.bisect_left(arr, target)


def _bisect_gen(n: int) -> tuple[list[int], int]:
    return (list(range(n)), n // 2)


def _quadratic_pairs(nums: list[int]) -> int:
    total = 0
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            total += nums[i] + nums[j]
    return total


def test_calibration_dict_lookup_constant():
    report = bigometer.assert_complexity(
        _dict_lookup,
        generator=_dict_gen,
        max_time="O(1)",
        retries=2,
        sizes=[1000, 5000, 20_000, 80_000],
        repeats=5,
        reuse_input=True,
    )
    assert report.time_complexity == ComplexityClass.CONSTANT


def test_calibration_bisect_sublinear():
    report = bigometer.assert_complexity(
        _bisect_search,
        generator=_bisect_gen,
        max_time="O(log n)",
        retries=2,
        sizes=[1000, 10_000, 100_000, 500_000],
        repeats=5,
        reuse_input=True,
    )
    assert TIER_ORDER[report.time_complexity] <= TIER_ORDER[ComplexityClass.LOGARITHMIC]


def _linear_loop(nums: list[int]) -> int:
    total = 0
    for x in nums:
        total += x
    return total


def test_calibration_sum_linear():
    report = bigometer.assert_complexity(
        _linear_loop,
        generator=lambda n: bigometer.generators.int_list(n, low=0, high=100),
        max_time="O(n)",
        retries=2,
        sizes=[500, 1000, 2000, 4000, 8000],
        repeats=5,
        reuse_input=True,
    )
    assert report.time_complexity == ComplexityClass.LINEAR


def test_calibration_builtin_sum_linear():
    report = bigometer.assert_complexity(
        sum,
        generator=lambda n: bigometer.generators.int_list(n, low=0, high=100),
        max_time="O(n)",
        retries=2,
        sizes=[500, 1000, 2000, 4000],
        repeats=7,
        reuse_input=True,
    )
    assert report.time_complexity == ComplexityClass.LINEAR


def test_calibration_sorted_linearithmic():
    report = bigometer.assert_complexity(
        sorted,
        generator=bigometer.generators.int_list,
        max_time="O(n log n)",
        retries=2,
        sizes=[1000, 2000, 4000, 8000, 16_000],
        repeats=7,
    )
    assert report.time_complexity in (
        ComplexityClass.LINEAR,
        ComplexityClass.LINEARITHMIC,
    )


def test_calibration_quadratic_nested_loop():
    report = bigometer.assert_complexity(
        _quadratic_pairs,
        generator=bigometer.generators.sorted_int_list,
        max_time="O(n^2)",
        retries=2,
        sizes=[50, 100, 150, 250, 400],
        repeats=5,
        reuse_input=True,
    )
    assert report.time_complexity == ComplexityClass.QUADRATIC
