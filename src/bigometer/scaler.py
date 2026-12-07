"""Input size scaling schedule and probe filtering for bigometer."""

from __future__ import annotations

from typing import Sequence

from bigometer.profiler_types import SizeMeasurement


DEFAULT_MIN_N = 8
DEFAULT_MAX_N = 65_536


def build_adaptive_sizes(
    min_n: int = DEFAULT_MIN_N,
    max_n: int = DEFAULT_MAX_N,
    factor: float = 2.0,
) -> list[int]:
    """Generate geometrically spaced input sizes from min_n up to max_n."""
    if min_n < 1:
        raise ValueError("min_n must be >= 1.")
    if max_n < min_n:
        raise ValueError("max_n must be >= min_n.")
    if factor <= 1.0:
        raise ValueError("factor must be > 1.0.")

    sizes: list[int] = []
    cur = min_n
    while cur <= max_n:
        sizes.append(cur)
        nxt = int(round(cur * factor))
        if nxt <= cur:
            nxt = cur + 1
        cur = nxt
    return sizes


def filter_probe_measurements(
    measurements: Sequence[SizeMeasurement],
    quantization_floor_seconds: float,
    probe_cutoff_n: int = 32,
) -> list[SizeMeasurement]:
    """
    Exclude tiny probe points (n <= 32) only when >= 3 larger points exist
    AND the tiny-n measurements sit near the timer quantization floor.
    This preserves small-n curves for O(2^n) exponential functions while
    avoiding CPython resize staircase noise on fast functions.
    """
    larger = [m for m in measurements if m.n > probe_cutoff_n]
    if len(larger) < 3:
        return list(measurements)

    kept = [
        m for m in measurements
        if m.n > probe_cutoff_n or m.time_seconds > quantization_floor_seconds
    ]
    return kept if len(kept) >= 3 else larger
