"""Safety guards: callable validation, predictive CPU/RAM gating, and subprocess isolation."""

from __future__ import annotations

import inspect
import multiprocessing
import pickle
import sys
from typing import Any, Callable

from bigometer.profiler_types import SizeMeasurement


def validate_callable(func: Any) -> None:
    """Validate that func is synchronous and callable."""
    if not callable(func):
        raise TypeError(f"Expected a callable, got {type(func).__name__}.")
    if inspect.iscoroutinefunction(func):
        raise TypeError(
            "bigometer does not directly benchmark 'async def' coroutines because calling "
            "them synchronously returns an unawaited coroutine in O(1). Wrap it with a "
            "sync adapter such as `lambda x: asyncio.run(coro(x))`."
        )


def check_picklable_for_isolation(func: Any, generator: Any) -> None:
    """Verify callables are picklable and importable on 'spawn' multiprocessing platforms."""
    if sys.platform in ("win32", "darwin"):
        main_mod = sys.modules.get("__main__")
        main_has_file = main_mod is not None and hasattr(main_mod, "__file__")
        for obj in (func, generator):
            if getattr(obj, "__module__", None) == "__main__" and not main_has_file:
                raise TypeError(
                    "isolate=True cannot run functions defined in an interactive session "
                    "(Jupyter cell or `python -c`) on Windows/macOS because spawned workers "
                    "cannot import `__main__`. Move them into a `.py` module and import them."
                )
    try:
        pickle.dumps(func)
        pickle.dumps(generator)
    except Exception as exc:
        raise TypeError(
            "isolate=True requires top-level picklable functions and generators "
            "(lambdas and nested closures cannot be pickled on Windows/macOS)."
        ) from exc


def predict_exceeds_budget(
    measurements: list[SizeMeasurement],
    next_n: int,
    elapsed_func_seconds: float,
    max_seconds: float,
    max_memory_bytes: int,
    repeats: int = 1,
    batch_target_seconds: float = 300e-6,
) -> str | None:
    """
    Extrapolate expected total step runtime & memory for `next_n` from prior steps.
    Returns a stop reason string if predicted to exceed remaining budget, else None.
    """
    if len(measurements) < 2:
        return None

    prev2, prev1 = measurements[-2], measurements[-1]
    n_ratio = max(next_n / max(prev1.n, 1), 1.0)
    prev_n_ratio = max(prev1.n / max(prev2.n, 1), 1.01)

    if prev2.time_seconds > 1e-9 and prev1.time_seconds > prev2.time_seconds:
        time_mult = prev1.time_seconds / prev2.time_seconds
        try:
            predicted_single_time = prev1.time_seconds * (time_mult ** (n_ratio / prev_n_ratio))
        except OverflowError:
            predicted_single_time = float("inf")
    else:
        predicted_single_time = prev1.time_seconds * n_ratio

    if predicted_single_time >= batch_target_seconds:
        expected_loops = 1
    else:
        expected_loops = min(1000, max(1, int(batch_target_seconds / max(predicted_single_time, 1e-9))))

    # Account for `repeats` timed calls plus 1 loop-probe and 1 memory-measurement call.
    predicted_step_seconds = predicted_single_time * (repeats * expected_loops + 2)
    remaining_seconds = max_seconds - elapsed_func_seconds
    if predicted_step_seconds > max(remaining_seconds, 0.0):
        return (
            f"Predictive CPU gate: n={next_n} projected at {predicted_step_seconds:.2f}s "
            f"({repeats} repeats, remaining budget {max(remaining_seconds, 0.0):.2f}s)."
        )

    prev1_total = prev1.peak_bytes + prev1.input_bytes
    prev2_total = prev2.peak_bytes + prev2.input_bytes
    if prev2_total > 0 and prev1_total > prev2_total:
        mem_mult = prev1_total / prev2_total
        try:
            predicted_bytes = prev1_total * (mem_mult ** (n_ratio / prev_n_ratio))
        except OverflowError:
            predicted_bytes = float("inf")
    else:
        predicted_bytes = float(prev1_total)

    if predicted_bytes > max_memory_bytes:
        return (
            f"Predictive RAM gate: n={next_n} projected at "
            f"{predicted_bytes / (1024 * 1024):.1f} MB (limit {max_memory_bytes / (1024 * 1024):.1f} MB)."
        )

    return None


def _isolated_worker(
    queue: multiprocessing.Queue,
    func: Callable[[Any], Any],
    generator: Callable[[int], Any],
    n: int,
    repeats: int,
    reuse_input: bool,
    memory_backend: str,
    batch_target_seconds: float,
) -> None:
    """Worker entrypoint for isolate=True subprocess execution."""
    try:
        from bigometer.sampler import measure_size

        measurement = measure_size(
            func=func,
            generator=generator,
            n=n,
            repeats=repeats,
            reuse_input=reuse_input,
            memory_backend=memory_backend,
            batch_target_seconds=batch_target_seconds,
        )
        queue.put(("ok", measurement))
    except RecursionError as exc:
        queue.put(("recursion", str(exc)))
    except Exception as exc:
        queue.put(("error", repr(exc)))


def run_isolated_step(
    func: Callable[[Any], Any],
    generator: Callable[[int], Any],
    n: int,
    repeats: int,
    reuse_input: bool,
    memory_backend: str,
    batch_target_seconds: float,
    step_timeout: float,
) -> SizeMeasurement:
    """Execute one size step inside an isolated worker process with hard timeout."""
    ctx = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue = ctx.Queue()
    proc = ctx.Process(
        target=_isolated_worker,
        args=(queue, func, generator, n, repeats, reuse_input, memory_backend, batch_target_seconds),
    )
    proc.start()
    proc.join(timeout=step_timeout)

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
        raise TimeoutError(f"Step n={n} exceeded hard timeout ({step_timeout:.2f}s).")

    if queue.empty():
        raise RuntimeError(f"Isolated worker exited unexpectedly for n={n} (exit code {proc.exitcode}).")

    status, payload = queue.get_nowait()
    if status == "ok":
        return payload
    if status == "recursion":
        raise RecursionError(payload)
    raise RuntimeError(f"Isolated execution failed at n={n}: {payload}")
