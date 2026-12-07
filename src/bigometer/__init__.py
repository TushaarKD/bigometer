"""bigometer: Zero-dependency empirical Time & Space Big-O analyzer."""

from bigometer import generators
from bigometer.assertions import assert_complexity
from bigometer.complexity import ComplexityClass, FitResult
from bigometer.profiler import analyze, analyze_multi, compare
from bigometer.profiler_types import ComplexityReport, SizeMeasurement
from bigometer.reporter import format_comparison, format_report

__all__ = [
    "ComplexityClass",
    "ComplexityReport",
    "FitResult",
    "SizeMeasurement",
    "analyze",
    "analyze_multi",
    "assert_complexity",
    "compare",
    "format_comparison",
    "format_report",
    "generators",
]

__version__ = "1.0.0"
