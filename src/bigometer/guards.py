"""Safety guards: callable validation, predictive CPU/RAM gating, and subprocess isolation."""

from __future__ import annotations

import inspect
import multiprocessing
import os
import pickle
import pickletools
import sys
import tempfile
import traceback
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


def _is_main_importable() -> bool:
    """Return True if __main__ can be re-imported by a spawned multiprocessing worker."""
    import builtins

    if callable(getattr(builtins, "get_ipython", None)):
        return False
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return False
    main_file = getattr(main_mod, "__file__", None)
    if isinstance(main_file, str) and main_file:
        if os.path.isfile(main_file):
            return True
        orig_dir = getattr(multiprocessing.process, "ORIGINAL_DIR", None)
        return isinstance(orig_dir, str) and os.path.isfile(os.path.join(orig_dir, main_file))
    spec_name = getattr(getattr(main_mod, "__spec__", None), "name", None)
    return bool(spec_name)


def _pickle_references_main(payload: bytes) -> bool:
    """Return True if a pickled stream resolves any global symbol from `__main__`."""
    memo: dict[int, str | None] = {}
    next_memo = 0
    str_seq: list[str] = []
    last_str: str | None = None
    str_ops = {
        "SHORT_BINUNICODE",
        "BINUNICODE",
        "BINUNICODE8",
        "UNICODE",
        "SHORT_BINSTRING",
        "BINSTRING",
        "STRING",
    }
    put_ops = {"PUT", "BINPUT", "LONG_BINPUT"}
    get_ops = {"GET", "BINGET", "LONG_BINGET"}

    for op, arg, _ in pickletools.genops(payload):
        name = op.name
        if name in str_ops:
            val = str(arg)
            str_seq.append(val)
            last_str = val
        elif name == "MEMOIZE":
            memo[next_memo] = last_str
            next_memo += 1
        elif name in put_ops:
            memo[int(arg)] = last_str
        elif name in get_ops:
            val = memo.get(int(arg))
            if val is not None:
                str_seq.append(val)
            else:
                str_seq.clear()
            last_str = val
        elif name == "GLOBAL":
            if str(arg).split(" ", 1)[0] == "__main__":
                return True
            str_seq.clear()
            last_str = None
        elif name == "STACK_GLOBAL":
            if len(str_seq) >= 2 and str_seq[-2] == "__main__":
                return True
            str_seq.clear()
            last_str = None
        elif name == "FRAME":
            continue
        else:
            str_seq.clear()
            last_str = None
    return False


def check_picklable_for_isolation(func: Any, generator: Any) -> None:
    """Verify callables are picklable and importable by spawned worker processes."""
    try:
        func_payload = pickle.dumps(func)
        gen_payload = pickle.dumps(generator)
    except Exception as exc:
        raise TypeError(
            "isolate=True requires top-level picklable functions and generators "
            "(lambdas and nested closures cannot be pickled)."
        ) from exc

    uses_main = (
        getattr(func, "__module__", None) == "__main__"
        or getattr(generator, "__module__", None) == "__main__"
        or _pickle_references_main(func_payload)
        or _pickle_references_main(gen_payload)
    )
    if uses_main and not _is_main_importable():
        raise TypeError(
            "isolate=True cannot run functions or generators defined in an interactive session "
            "(Jupyter/Colab cell, REPL, or `python -c`) because spawned workers cannot import "
            "`__main__`. Move them into a `.py` module and import them, or set `isolate=False`."
        )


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
    func_payload: bytes,
    gen_payload: bytes,
    n: int,
    repeats: int,
    reuse_input: bool,
    memory_backend: str,
    batch_target_seconds: float,
    stderr_path: str,
) -> None:
    """Worker entrypoint for isolate=True subprocess execution."""
    orig_stderr = sys.stderr
    with open(stderr_path, "w", encoding="utf-8", errors="replace") as err_file:
        try:
            os.dup2(err_file.fileno(), 2)
        except OSError:
            pass
        sys.stderr = err_file
        try:
            from bigometer.sampler import measure_size

            func = pickle.loads(func_payload)
            generator = pickle.loads(gen_payload)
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
        except BaseException:
            err_file.flush()
            queue.put(("error", traceback.format_exc().strip()))
        finally:
            err_file.flush()
            sys.stderr = orig_stderr


def _read_worker_stderr(stderr_path: str, max_chars: int = 4000) -> str:
    """Read captured worker stderr output safely, keeping the trailing tail."""
    try:
        with open(stderr_path, encoding="utf-8", errors="replace") as err_file:
            text = err_file.read().strip()
    except OSError:
        return ""
    if len(text) > max_chars:
        return f"...{text[-max_chars:]}"
    return text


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
    try:
        func_payload = pickle.dumps(func)
        gen_payload = pickle.dumps(generator)
    except Exception as exc:
        raise TypeError(
            "isolate=True requires top-level picklable functions and generators "
            "(lambdas and nested closures cannot be pickled)."
        ) from exc

    fd, stderr_path = tempfile.mkstemp(prefix="bigometer_worker_", suffix=".err")
    os.close(fd)

    ctx = multiprocessing.get_context("spawn")
    queue: multiprocessing.Queue = ctx.Queue()
    proc = ctx.Process(
        target=_isolated_worker,
        args=(
            queue,
            func_payload,
            gen_payload,
            n,
            repeats,
            reuse_input,
            memory_backend,
            batch_target_seconds,
            stderr_path,
        ),
    )
    try:
        proc.start()
        proc.join(timeout=step_timeout)

        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=1.0)
            raise TimeoutError(f"Step n={n} exceeded hard timeout ({step_timeout:.2f}s).")

        stderr_text = _read_worker_stderr(stderr_path)
        if queue.empty():
            detail = f"\nWorker stderr:\n{stderr_text}" if stderr_text else ""
            raise RuntimeError(
                f"Isolated worker exited unexpectedly for n={n} (exit code {proc.exitcode}).{detail}"
            )

        status, payload = queue.get_nowait()
        if status == "ok":
            if stderr_text and sys.stderr is not None:
                sys.stderr.write(f"{stderr_text}\n")
            return payload
        if status == "recursion":
            raise RecursionError(payload)
        detail = f"\nWorker stderr:\n{stderr_text}" if stderr_text and stderr_text not in payload else ""
        raise RuntimeError(f"Isolated execution failed at n={n}:\n{payload}{detail}")
    finally:
        try:
            os.unlink(stderr_path)
        except OSError:
            pass
