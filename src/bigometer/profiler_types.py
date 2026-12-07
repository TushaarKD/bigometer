"""Shared data structures for profiler measurements and complexity reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bigometer.complexity import ComplexityClass, FitResult


@dataclass(frozen=True)
class SizeMeasurement:
    """Measured runtime and peak auxiliary memory for a single input size n."""

    n: int
    time_seconds: float
    peak_bytes: int
    loops: int = 1
    input_bytes: int = 0


@dataclass
class ComplexityReport:
    """Full empirical time & space complexity report for a callable."""

    name: str
    time_complexity: ComplexityClass
    space_complexity: ComplexityClass
    time_fit: FitResult | None
    space_fit: FitResult | None
    measurements: list[SizeMeasurement]
    stopped_early: bool = False
    stop_reason: str | None = None
    time_ambiguous_with: ComplexityClass | None = None
    space_ambiguous_with: ComplexityClass | None = None
    warnings: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        from bigometer.reporter import format_report

        return format_report(self)

    def _repr_html_(self) -> str:
        from bigometer.reporter import format_report_html

        return format_report_html(self)

    def to_dict(self) -> dict[str, object]:
        from bigometer.reporter import report_to_dict

        return report_to_dict(self)

    def to_markdown(self) -> str:
        from bigometer.reporter import format_report_markdown

        return format_report_markdown(self)

    def to_json(self, indent: int = 2) -> str:
        import json

        return json.dumps(self.to_dict(), indent=indent)
