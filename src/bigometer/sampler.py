"""Timing and memory sampling primitives with GC isolation and dual backends."""

from __future__ import annotations

import ctypes
import gc
import sys
import time
import tracemalloc
from typing import Any, Callable

from bigometer.profiler_types import SizeMeasurement


BATCH_MEMORY_BUDGET_BYTES = 10 * 1024 * 1024  # 10 MB cap for pre-allocated batched inputs


def calibrate_batch_target_seconds() -> float:
    """Compute minimum timed block duration from perf_counter clock resolution."""
    clock_res = time.get_clock_info("perf_counter").resolution
    return max(300e-6, clock_res * 2000.0)


def cpu_warmup(
    func: Callable[[Any], Any],
    generator: Callable[[int], Any],
    n: int,
    warmup_seconds: float = 0.03,
) -> None:
    """Run short time-bounded warmup so CPU frequency governors and caches stabilize."""
    if warmup_seconds <= 0.0:
        return
    deadline = time.perf_counter() + warmup_seconds
    data = generator(n)
    func(data)
    while time.perf_counter() < deadline:
        data = generator(n)
        func(data)


def _get_process_rss_bytes() -> int:
    """Return current process Resident Set Size (RSS) in bytes using pure stdlib."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
        return 0

    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports in KiB.
    return int(rss if sys.platform == "darwin" else rss * 1024)


def _measure_single_input_bytes(generator: Callable[[int], Any], n: int) -> int:
    """Measure deep heap bytes allocated by a single generator(n) call."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        gc.collect()
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        sample = generator(n)
        _, peak = tracemalloc.get_traced_memory()
        del sample
        return max(64, peak - before)
    finally:
        if not was_tracing:
            tracemalloc.stop()


def _determine_loops(
    func: Callable[[Any], Any],
    generator: Callable[[int], Any],
    n: int,
    reuse_input: bool,
    batch_target_seconds: float,
) -> int:
    """
    Determine inner-loop batch count via timeit-style 1-2-5 scaling
    so fast calls reliably clear timer quantization without single-probe jitter.
    """
    max_loops = 50_000 if reuse_input else 1_000
    if not reuse_input:
        single_bytes = _measure_single_input_bytes(generator, n)
        max_loops = min(max_loops, max(1, BATCH_MEMORY_BUDGET_BYTES // single_bytes))

    probe_data = generator(n) if reuse_input else None
    loops = 1
    while loops <= max_loops:
        if reuse_input:
            t0 = time.perf_counter()
            for _ in range(loops):
                func(probe_data)
            elapsed = time.perf_counter() - t0
        else:
            batch = [generator(n) for _ in range(loops)]
            t0 = time.perf_counter()
            for item in batch:
                func(item)
            elapsed = time.perf_counter() - t0
            del batch

        if elapsed >= batch_target_seconds:
            return loops

        # 1 -> 2 -> 5 -> 10 -> 20 -> 50 ...
        next_loops = loops * 2 if str(loops)[0] != "2" else (loops * 5) // 2
        if next_loops > max_loops:
            return loops
        loops = next_loops

    return max_loops


def _measure_time_with_gc_guard(
    func: Callable[[Any], Any],
    generator: Callable[[int], Any],
    n: int,
    repeats: int,
    loops: int,
    reuse_input: bool,
) -> float:
    """Measure minimum (best) per-call runtime in seconds with cyclic GC paused safely."""
    samples: list[float] = []
    was_gc_enabled = gc.isenabled()
    shared_item = generator(n) if reuse_input else None
    try:
        for _ in range(repeats):
            if reuse_input:
                batch = [shared_item]
            elif loops == 1:
                batch = [generator(n)]
            else:
                batch = [generator(n) for _ in range(loops)]

            gc.collect()
            gc.disable()
            try:
                if loops == 1:
                    item = batch[0]
                    start = time.perf_counter()
                    func(item)
                    elapsed = time.perf_counter() - start
                elif reuse_input:
                    item = batch[0]
                    start = time.perf_counter()
                    for _ in range(loops):
                        func(item)
                    elapsed = (time.perf_counter() - start) / loops
                else:
                    start = time.perf_counter()
                    for item in batch:
                        func(item)
                    elapsed = (time.perf_counter() - start) / loops
            finally:
                if was_gc_enabled:
                    gc.enable()

            samples.append(elapsed)
            del batch
    finally:
        del shared_item
        if was_gc_enabled and not gc.isenabled():
            gc.enable()

    return min(samples)


def _measure_peak_memory(
    func: Callable[[Any], Any],
    generator: Callable[[int], Any],
    n: int,
    memory_backend: str,
) -> tuple[int, int]:
    """Measure (auxiliary_peak_bytes, input_bytes) using tracemalloc or stdlib OS RSS."""
    if memory_backend == "rss":
        gc.collect()
        rss_before_gen = _get_process_rss_bytes()
        data = generator(n)
        rss_before = _get_process_rss_bytes()
        result = func(data)
        rss_after = _get_process_rss_bytes()
        del result
        del data
        return max(0, rss_after - rss_before), max(0, rss_before - rss_before_gen)

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        gc.collect()
        before_gen, _ = tracemalloc.get_traced_memory()
        data = generator(n)
        after_gen, _ = tracemalloc.get_traced_memory()
        input_bytes = max(0, after_gen - before_gen)

        tracemalloc.reset_peak()
        current_before, _ = tracemalloc.get_traced_memory()
        result = func(data)
        _, peak_after = tracemalloc.get_traced_memory()
        del result
        del data
        return max(0, peak_after - current_before), input_bytes
    finally:
        if not was_tracing:
            tracemalloc.stop()


def measure_size(
    func: Callable[[Any], Any],
    generator: Callable[[int], Any],
    n: int,
    repeats: int,
    reuse_input: bool,
    memory_backend: str,
    batch_target_seconds: float,
) -> SizeMeasurement:
    """Measure best runtime, auxiliary peak memory, and input memory for size n."""
    loops = _determine_loops(func, generator, n, reuse_input, batch_target_seconds)
    time_sec = _measure_time_with_gc_guard(func, generator, n, repeats, loops, reuse_input)
    peak_bytes, input_bytes = _measure_peak_memory(func, generator, n, memory_backend)
    return SizeMeasurement(
        n=n,
        time_seconds=time_sec,
        peak_bytes=peak_bytes,
        loops=loops,
        input_bytes=input_bytes,
    )
