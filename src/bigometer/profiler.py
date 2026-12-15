"""Public profiler API coordinating guards, scaling, sampling, and curve fitting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from bigometer.complexity import ComplexityClass, fit_complexity
from bigometer.guards import (
    check_picklable_for_isolation,
    predict_exceeds_budget,
    run_isolated_step,
    validate_callable,
)
from bigometer.profiler_types import ComplexityReport, SizeMeasurement
from bigometer.sampler import calibrate_batch_target_seconds, cpu_warmup, measure_size
from bigometer.scaler import build_adaptive_sizes, filter_probe_measurements


def analyze(
    func: Callable[[Any], Any],
    generator: Callable[[int], Any],
    sizes: Sequence[int] | None = None,
    repeats: int = 5,
    warmup: bool = True,
    max_seconds: float = 5.0,
    max_memory_mb: float = 512.0,
    max_n: int = 65_536,
    reuse_input: bool = False,
    memory_backend: str = "tracemalloc",
    isolate: bool = False,
    step_timeout: float = 5.0,
    include_exponential: bool = False,
    name: str | None = None,
) -> ComplexityReport:
    """
    Empirically estimate Time and Space Big-O complexity of `func`.

    Parameters
    ----------
    func:
        Synchronous callable accepting a single argument produced by `generator(n)`.
    generator:
        Callable accepting `n: int` and returning an input of size `n`.
    sizes:
        Optional sequence of >= 3 input sizes. If None, uses adaptive geometric scaling up to `max_n`.
    repeats:
        Number of timed runs per size (median is used).
    warmup:
        Run a short (~30ms) CPU warmup on the initial size before measuring.
    max_seconds:
        Total function runtime budget in seconds (generator time excluded).
    max_memory_mb:
        Predictive/observed auxiliary RAM ceiling in megabytes.
    max_n:
        Hard upper bound on adaptive input size `n`.
    reuse_input:
        Set True only for strictly non-mutating (read-only) functions to share inputs
        across batched calls. Never enable for in-place mutators (e.g., ``list.sort()``),
        as subsequent repeats will measure the already-mutated input and skew the curve.
    memory_backend:
        "tracemalloc" (default, Python heap) or "rss" (stdlib OS process RSS for C extensions).
    isolate:
        Run each size step in an isolated worker process with hard `step_timeout` termination.
    step_timeout:
        Per-step hard timeout in seconds when `isolate=True`.
    include_exponential:
        Whether to evaluate O(2^n) as a candidate class (safe for n <= 30).
    name:
        Optional display name for the function in reports.
    """
    validate_callable(func)
    if memory_backend not in ("tracemalloc", "rss"):
        raise ValueError("memory_backend must be 'tracemalloc' or 'rss'.")
    if repeats < 1:
        raise ValueError("repeats must be >= 1.")
    if sizes is not None and len(sizes) < 3:
        raise ValueError("Provide at least 3 input sizes to estimate complexity.")
    if isolate:
        check_picklable_for_isolation(func, generator)

    target_sizes = list(sizes) if sizes is not None else build_adaptive_sizes(max_n=max_n)
    func_name = name or getattr(func, "__qualname__", None) or getattr(func, "__name__", "func")
    batch_target = calibrate_batch_target_seconds()
    max_memory_bytes = int(max_memory_mb * 1024 * 1024)

    if warmup and not isolate:
        try:
            cpu_warmup(func, generator, target_sizes[0])
        except RecursionError:
            pass

    measurements: list[SizeMeasurement] = []
    warnings: list[str] = []
    elapsed_func_seconds = 0.0
    stopped_early = False
    stop_reason: str | None = None

    for n in target_sizes:
        # Check hard elapsed budget & predictive CPU/RAM gates before running n.
        if measurements and elapsed_func_seconds > max_seconds:
            stopped_early = True
            stop_reason = f"Elapsed function time {elapsed_func_seconds:.2f}s exceeded max_seconds={max_seconds:.2f}s."
            break

        if measurements and (measurements[-1].peak_bytes + measurements[-1].input_bytes) > max_memory_bytes:
            stopped_early = True
            stop_reason = f"Observed memory (input + aux) exceeded max_memory_mb={max_memory_mb:.1f} MB."
            break

        pred_reason = predict_exceeds_budget(
            measurements=measurements,
            next_n=n,
            elapsed_func_seconds=elapsed_func_seconds,
            max_seconds=max_seconds,
            max_memory_bytes=max_memory_bytes,
            repeats=repeats,
            batch_target_seconds=batch_target,
        )
        if pred_reason is not None:
            stopped_early = True
            stop_reason = pred_reason
            break

        t_step_start = time.perf_counter()
        try:
            if isolate:
                m = run_isolated_step(
                    func=func,
                    generator=generator,
                    n=n,
                    repeats=repeats,
                    reuse_input=reuse_input,
                    memory_backend=memory_backend,
                    batch_target_seconds=batch_target,
                    step_timeout=step_timeout,
                )
            else:
                m = measure_size(
                    func=func,
                    generator=generator,
                    n=n,
                    repeats=repeats,
                    reuse_input=reuse_input,
                    memory_backend=memory_backend,
                    batch_target_seconds=batch_target,
                )
        except (RecursionError, TimeoutError) as exc:
            stopped_early = True
            stop_reason = f"Stopped at n={n}: {exc}"
            warnings.append(stop_reason)
            break

        # Track approximate function measurement time without inflating tiny fast steps.
        elapsed_func_seconds += min(time.perf_counter() - t_step_start, m.time_seconds * repeats * m.loops + 0.002)
        measurements.append(m)

    fit_points = (
        filter_probe_measurements(measurements, quantization_floor_seconds=batch_target * 0.5)
        if sizes is None
        else measurements
    )

    if len(fit_points) < 3:
        return ComplexityReport(
            name=func_name,
            time_complexity=ComplexityClass.INDETERMINATE,
            space_complexity=ComplexityClass.INDETERMINATE,
            time_fit=None,
            space_fit=None,
            measurements=measurements,
            stopped_early=stopped_early,
            stop_reason=stop_reason or "Fewer than 3 valid input sizes completed.",
            warnings=warnings,
        )

    measured_sizes = [m.n for m in fit_points]
    times = [m.time_seconds for m in fit_points]
    memories = [float(m.peak_bytes) for m in fit_points]

    time_fit, _, time_ambig = fit_complexity(
        measured_sizes, times, include_exponential=include_exponential, min_delta=2e-6
    )
    space_fit, _, space_ambig = fit_complexity(
        measured_sizes, memories, include_exponential=include_exponential, min_delta=512.0
    )

    if time_ambig is not None and time_ambig != time_fit.complexity:
        warnings.append(
            f"Time complexity close between {time_fit.complexity.value} and {time_ambig.value} (low confidence)."
        )
    if space_ambig is not None and space_ambig != space_fit.complexity:
        warnings.append(
            f"Space complexity close between {space_fit.complexity.value} and {space_ambig.value} (low confidence)."
        )

    return ComplexityReport(
        name=func_name,
        time_complexity=time_fit.complexity,
        space_complexity=space_fit.complexity,
        time_fit=time_fit,
        space_fit=space_fit,
        measurements=measurements,
        stopped_early=stopped_early,
        stop_reason=stop_reason,
        time_ambiguous_with=time_ambig,
        space_ambiguous_with=space_ambig,
        warnings=warnings,
    )


def compare(
    funcs: Iterable[Callable[[Any], Any]],
    generator: Callable[[int], Any],
    **kwargs: Any,
) -> list[ComplexityReport]:
    """Analyze multiple functions on the same input generator and return their reports."""
    return [analyze(fn, generator, **kwargs) for fn in funcs]


@dataclass(frozen=True)
class _SweepGenerator:
    """Picklable top-level parameter-sweep adapter for analyze_multi()."""

    param_builder: Callable[..., Any]
    vary_param: str
    fixed_params: dict[str, Any]

    def __call__(self, n: int) -> Any:
        call_kwargs = dict(self.fixed_params)
        call_kwargs[self.vary_param] = n
        return self.param_builder(**call_kwargs)


def analyze_multi(
    func: Callable[[Any], Any],
    param_builder: Callable[..., Any],
    vary_param: str,
    fixed_params: dict[str, Any],
    sizes: Sequence[int] | None = None,
    **kwargs: Any,
) -> ComplexityReport:
    """
    Sweep one parameter (`vary_param`) while holding `fixed_params` constant.
    Labels the report explicitly as a partial complexity sweep.
    """
    fixed_desc = ", ".join(f"{k}={v}" for k, v in sorted(fixed_params.items()))
    base_name = kwargs.pop("name", None) or getattr(func, "__qualname__", None) or getattr(func, "__name__", "func")
    report_name = f"{base_name} [sweep {vary_param} | {fixed_desc}]"

    gen = _SweepGenerator(param_builder=param_builder, vary_param=vary_param, fixed_params=dict(fixed_params))
    report = analyze(func, gen, sizes=sizes, name=report_name, **kwargs)
    if report.time_complexity == ComplexityClass.CONSTANT and fixed_params:
        report.warnings.append(
            f"Swept '{vary_param}' looks O(1); check whether fixed params ({fixed_desc}) dominate baseline runtime."
        )
    return report
