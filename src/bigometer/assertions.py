"""Flake-resistant CI assertions for Big-O time and space bounds."""

from __future__ import annotations

from typing import Any, Callable

from bigometer.complexity import TIER_ORDER, ComplexityClass
from bigometer.profiler import analyze
from bigometer.profiler_types import ComplexityReport


def _coerce_complexity(value: ComplexityClass | str) -> ComplexityClass:
    if isinstance(value, ComplexityClass):
        return value
    normalized = value.strip()
    for cls in ComplexityClass:
        if cls.value.lower() == normalized.lower() or cls.name.lower() == normalized.lower():
            return cls
    raise ValueError(f"Unknown complexity class: {value!r}")


def assert_complexity(
    func: Callable[[Any], Any],
    generator: Callable[[int], Any],
    max_time: ComplexityClass | str | None = None,
    max_space: ComplexityClass | str | None = None,
    retries: int = 2,
    allow_indeterminate: bool = False,
    **analyze_kwargs: Any,
) -> ComplexityReport:
    """
    Assert that `func` stays within `max_time` and/or `max_space` Big-O upper bounds.

    Retries up to `retries` times on failure to filter transient CI runner jitter.
    INDETERMINATE always fails unless `allow_indeterminate=True`.
    """
    if max_time is None and max_space is None:
        raise ValueError("Provide at least one of max_time or max_space.")
    if retries < 0:
        raise ValueError("retries must be >= 0.")

    time_limit = _coerce_complexity(max_time) if max_time is not None else None
    space_limit = _coerce_complexity(max_space) if max_space is not None else None

    last_failure = ""
    last_report: ComplexityReport | None = None

    for attempt in range(retries + 1):
        report = analyze(func, generator, **analyze_kwargs)
        last_report = report
        failures: list[str] = []

        if time_limit is not None:
            if report.time_complexity == ComplexityClass.INDETERMINATE:
                if not allow_indeterminate:
                    failures.append(f"Time complexity is INDETERMINATE ({report.stop_reason}).")
            elif TIER_ORDER[report.time_complexity] > TIER_ORDER[time_limit]:
                failures.append(
                    f"Time complexity {report.time_complexity.value} exceeds max_time={time_limit.value}."
                )

        if space_limit is not None:
            if report.space_complexity == ComplexityClass.INDETERMINATE:
                if not allow_indeterminate:
                    failures.append(f"Space complexity is INDETERMINATE ({report.stop_reason}).")
            elif TIER_ORDER[report.space_complexity] > TIER_ORDER[space_limit]:
                failures.append(
                    f"Space complexity {report.space_complexity.value} exceeds max_space={space_limit.value}."
                )

        if not failures:
            return report

        last_failure = f"[Attempt {attempt + 1}/{retries + 1}] " + " ".join(failures)

    assert last_report is not None
    raise AssertionError(f"{last_failure}\n{last_report}")
