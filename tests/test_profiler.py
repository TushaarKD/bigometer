"""Integration tests for profiler, guards, assertions, generators, and multi-param sweeps."""

import builtins
import os
import subprocess
import sys
import time

import pytest

import bigometer
from bigometer.complexity import ComplexityClass, FitResult


def _constant_fn(nums: list[int]) -> int:
    return nums[0] if nums else 0


def _linear_copy_fn(nums: list[int]) -> list[int]:
    # Offset by +1000 so CPython's -5..256 small-int cache does not skew small-n heap bytes.
    return [x + 1000 for x in nums]


def _deep_recurse(nums: list[int]) -> int:
    def _walk(i: int) -> int:
        if i >= len(nums):
            return 0
        return 1 + _walk(i + 1)

    return _walk(0)


async def _async_fn(nums: list[int]) -> int:
    return len(nums)


def _sleep_hang(nums: list[int]) -> int:
    time.sleep(1.0)
    return len(nums)


def _sleep_proportional(nums: list[int]) -> int:
    time.sleep(0.00025 * len(nums))
    return len(nums)


def _sort_words(words: list[str]) -> list[str]:
    return ["".join(sorted(w)) for w in words]


def _raise_worker_error(nums: list[int]) -> int:
    raise ValueError("boom from worker")


def _crash_with_stderr(nums: list[int]) -> int:
    sys.stderr.write("fatal native stderr detail\n")
    sys.stderr.flush()
    os._exit(2)


def test_analyze_constant_time_and_space():
    report = bigometer.analyze(
        _constant_fn,
        generator=bigometer.generators.sorted_int_list,
        sizes=[100, 500, 1000, 5000],
        repeats=3,
        reuse_input=True,
    )
    assert report.time_complexity == ComplexityClass.CONSTANT
    assert report.space_complexity == ComplexityClass.CONSTANT
    assert len(report.measurements) == 4


def test_analyze_linear_space():
    report = bigometer.analyze(
        _linear_copy_fn,
        generator=bigometer.generators.sorted_int_list,
        sizes=[500, 1500, 3000, 6000],
        repeats=3,
    )
    assert report.space_complexity == ComplexityClass.LINEAR
    assert "bigometer:" in str(report)
    assert "<table>" in report._repr_html_()


def test_async_callable_rejected():
    with pytest.raises(TypeError, match="async def"):
        bigometer.analyze(_async_fn, generator=bigometer.generators.sorted_int_list, sizes=[10, 20, 30])


def test_recursion_error_returns_indeterminate_when_under_three_points():
    report = bigometer.analyze(
        _deep_recurse,
        generator=bigometer.generators.sorted_int_list,
        sizes=[1200, 2400, 4800],
        repeats=1,
        warmup=False,
    )
    assert report.time_complexity == ComplexityClass.INDETERMINATE
    assert report.stopped_early is True


def test_assert_complexity_rejects_indeterminate_by_default():
    with pytest.raises(AssertionError, match="INDETERMINATE"):
        bigometer.assert_complexity(
            _deep_recurse,
            generator=bigometer.generators.sorted_int_list,
            max_time="O(n)",
            retries=0,
            sizes=[1200, 2400, 4800],
            repeats=1,
            warmup=False,
        )


def test_assert_complexity_passes_within_bound():
    report = bigometer.assert_complexity(
        _constant_fn,
        generator=bigometer.generators.sorted_int_list,
        max_time="O(n)",
        max_space="O(1)",
        sizes=[100, 500, 1000, 5000],
        repeats=3,
        reuse_input=True,
    )
    assert report.time_complexity == ComplexityClass.CONSTANT


def test_binary_tree_generator_links_full_tree():
    root = bigometer.generators.binary_tree(7)
    assert root is not None
    assert root.left is not None and root.left.left is not None
    assert root.right is not None and root.right.right is not None


def test_analyze_multi_labels_sweep():
    def _join_words(words: list[str]) -> list[str]:
        return ["".join(sorted(w)) for w in words]

    report = bigometer.analyze_multi(
        _join_words,
        param_builder=bigometer.generators.word_list,
        vary_param="n",
        fixed_params={"word_len": 5},
        sizes=[100, 500, 1000, 5000],
        repeats=2,
    )
    assert "sweep n | word_len=5" in report.name


def test_compare_returns_reports_for_all_funcs():
    reports = bigometer.compare(
        [_constant_fn, _linear_copy_fn],
        generator=bigometer.generators.sorted_int_list,
        sizes=[100, 500, 1000],
        repeats=2,
    )
    assert len(reports) == 2
    table = bigometer.format_comparison(reports)
    assert "_constant_fn" in table
    assert "_linear_copy_fn" in table


def test_adaptive_sizes_default_none():
    report = bigometer.analyze(
        _constant_fn,
        generator=bigometer.generators.sorted_int_list,
        max_n=2048,
        repeats=3,
        reuse_input=True,
    )
    assert report.time_complexity == ComplexityClass.CONSTANT
    assert len(report.measurements) >= 4


def test_isolate_subprocess_mode():
    report = bigometer.analyze(
        _linear_copy_fn,
        generator=bigometer.generators.sorted_int_list,
        sizes=[500, 1500, 3000, 6000],
        repeats=2,
        isolate=True,
    )
    assert report.space_complexity == ComplexityClass.LINEAR


def test_isolate_step_timeout_stops_early():
    report = bigometer.analyze(
        _sleep_hang,
        generator=bigometer.generators.sorted_int_list,
        sizes=[10, 20, 30],
        repeats=1,
        isolate=True,
        step_timeout=0.15,
    )
    assert report.stopped_early is True
    assert report.time_complexity == ComplexityClass.INDETERMINATE


def test_rss_memory_backend():
    report = bigometer.analyze(
        _linear_copy_fn,
        generator=bigometer.generators.sorted_int_list,
        sizes=[100, 500, 1000],
        repeats=2,
        memory_backend="rss",
    )
    assert len(report.measurements) == 3


def test_heavy_generator_hits_memory_gate():
    report = bigometer.analyze(
        _constant_fn,
        generator=bigometer.generators.matrix,
        max_memory_mb=0.5,
        max_n=4096,
        repeats=1,
    )
    assert report.stopped_early is True
    assert report.stop_reason is not None
    assert "RAM" in report.stop_reason or "memory" in report.stop_reason


def test_predictive_cpu_gate_accounts_for_repeats():
    report = bigometer.analyze(
        _sleep_proportional,
        generator=bigometer.generators.sorted_int_list,
        sizes=[100, 200, 400, 800],
        repeats=5,
        max_seconds=0.85,
        warmup=False,
    )
    assert report.stopped_early is True
    assert len(report.measurements) < 4
    assert report.stop_reason is not None and (
        "Predictive CPU gate" in report.stop_reason or "Elapsed function time" in report.stop_reason
    )


def test_predict_exceeds_budget_accounts_for_repeats_unit():
    from bigometer.guards import predict_exceeds_budget
    from bigometer.profiler_types import SizeMeasurement

    m1 = SizeMeasurement(n=100, time_seconds=0.05, peak_bytes=100, loops=1, input_bytes=100)
    m2 = SizeMeasurement(n=200, time_seconds=0.20, peak_bytes=100, loops=1, input_bytes=100)
    # Next step n=400 projects 0.80s single-call; with repeats=5 -> 5.60s > 3.0s remaining, repeats=1 -> 2.40s <= 3.0s.
    assert predict_exceeds_budget([m1, m2], next_n=400, elapsed_func_seconds=0.5, max_seconds=3.5, max_memory_bytes=10**8, repeats=5) is not None
    assert predict_exceeds_budget([m1, m2], next_n=400, elapsed_func_seconds=0.5, max_seconds=3.5, max_memory_bytes=10**8, repeats=1) is None


def test_reuse_input_calls_generator_once_in_timed_repeats():
    from bigometer.sampler import _measure_time_with_gc_guard

    calls = 0

    def _counting_gen(n: int) -> list[int]:
        nonlocal calls
        calls += 1
        return list(range(n))

    _measure_time_with_gc_guard(
        _constant_fn,
        generator=_counting_gen,
        n=100,
        repeats=5,
        loops=10,
        reuse_input=True,
    )
    assert calls == 1


def test_cli_version_and_cwd_import(tmp_path, monkeypatch, capsys):
    from bigometer import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert bigometer.__version__ == "1.0.1"
    assert "bigometer 1.0.1" in capsys.readouterr().out

    mod_file = tmp_path / "local_target_mod.py"
    mod_file.write_text("def fast_len(xs):\n    return len(xs)\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    loaded = cli._load_target("local_target_mod:fast_len")
    assert loaded([1, 2, 3]) == 3


def test_html_report_renders_ambiguity_and_warnings():
    from bigometer.profiler_types import ComplexityReport, SizeMeasurement

    report = ComplexityReport(
        name="long_sample_func",
        time_complexity=ComplexityClass.LINEAR,
        space_complexity=ComplexityClass.CONSTANT,
        time_fit=None,
        space_fit=None,
        measurements=[SizeMeasurement(n=100, time_seconds=0.001, peak_bytes=128, loops=5)],
        stopped_early=True,
        stop_reason="budget <test>",
        time_ambiguous_with=ComplexityClass.LINEARITHMIC,
        warnings=["check <cache>"],
    )
    html_out = report._repr_html_()
    assert "<th>Min Time</th>" in html_out
    assert "O(n log n) [low confidence]" in html_out
    assert "R&sup2;=n/a, NRMSE=n/a" in html_out
    assert "Stopped early: budget &lt;test&gt;" in html_out
    assert "Warning: check &lt;cache&gt;" in html_out


def test_html_report_includes_r2_and_nrmse():
    from bigometer.profiler_types import ComplexityReport, SizeMeasurement

    report = ComplexityReport(
        name="html_metrics_func",
        time_complexity=ComplexityClass.LINEAR,
        space_complexity=ComplexityClass.CONSTANT,
        time_fit=FitResult(
            complexity=ComplexityClass.LINEAR,
            nrmse=0.042,
            r_squared=0.998,
            slope=1.0,
            intercept=0.0,
        ),
        space_fit=FitResult(
            complexity=ComplexityClass.CONSTANT,
            nrmse=0.011,
            r_squared=1.000,
            slope=0.0,
            intercept=64.0,
        ),
        measurements=[SizeMeasurement(n=100, time_seconds=0.001, peak_bytes=64, loops=5)],
    )
    html_out = report._repr_html_()
    assert "R&sup2;=0.998, NRMSE=0.042" in html_out
    assert "R&sup2;=1.000, NRMSE=0.011" in html_out


def test_markdown_and_json_report_and_cli_compare(capsys):
    import json
    from bigometer import cli

    r = bigometer.analyze(
        _constant_fn,
        generator=bigometer.generators.sorted_int_list,
        sizes=[100, 500, 1000],
        repeats=2,
        reuse_input=True,
    )
    assert "| `n` | Min Time (ms) |" in r.to_markdown()
    parsed = json.loads(r.to_json())
    assert parsed["time_complexity"] == "O(1)"
    assert len(parsed["measurements"]) == 3

    md_table = bigometer.format_comparison([r], fmt="markdown")
    assert "| Function | Time | Space |" in md_table

    cli.main(["builtins:sum", "builtins:len", "--generator", "sorted_int_list", "--sizes", "100", "500", "1000", "--format", "json"])
    cli_out = json.loads(capsys.readouterr().out)
    assert len(cli_out) == 2
    assert {item["name"] for item in cli_out} == {"sum", "len"}


def test_analyze_multi_with_isolate_true():
    report = bigometer.analyze_multi(
        _sort_words,
        param_builder=bigometer.generators.word_list,
        vary_param="n",
        fixed_params={"word_len": 5},
        sizes=[100, 500, 1500],
        repeats=2,
        isolate=True,
    )
    assert "sweep n | word_len=5" in report.name
    assert report.space_complexity == ComplexityClass.LINEAR


def test_isolate_rejects_interactive_main_across_all_platforms(monkeypatch, tmp_path):
    from bigometer.guards import check_picklable_for_isolation
    from bigometer.profiler import _SweepGenerator

    def _test_interactive_fn(xs):
        return len(xs)

    _test_interactive_fn.__module__ = "__main__"
    _test_interactive_fn.__qualname__ = "_test_interactive_fn"
    main_mod = sys.modules["__main__"]
    monkeypatch.setattr(main_mod, "_test_interactive_fn", _test_interactive_fn, raising=False)
    sweep_gen = _SweepGenerator(
        param_builder=_test_interactive_fn,
        vary_param="n",
        fixed_params={"note": "__main__"},
    )

    real_script = tmp_path / "valid_script.py"
    real_script.write_text("def ok(): pass\n", encoding="utf-8")

    for platform in ("linux", "darwin", "win32"):
        monkeypatch.setattr(sys, "platform", platform)

        # Missing __file__ and __spec__ (Colab/Jupyter/REPL/`python -c`)
        monkeypatch.delattr(main_mod, "__file__", raising=False)
        monkeypatch.setattr(main_mod, "__spec__", None, raising=False)
        with pytest.raises(TypeError, match="interactive session"):
            check_picklable_for_isolation(_test_interactive_fn, bigometer.generators.sorted_int_list)
        with pytest.raises(TypeError, match="interactive session"):
            check_picklable_for_isolation(_linear_copy_fn, sweep_gen)

        # Non-existent __file__ path
        monkeypatch.setattr(main_mod, "__file__", str(tmp_path / "missing_cell.py"), raising=False)
        with pytest.raises(TypeError, match="interactive session"):
            check_picklable_for_isolation(_test_interactive_fn, bigometer.generators.sorted_int_list)

        # Active IPython/Jupyter kernel even if __file__ exists
        monkeypatch.setattr(main_mod, "__file__", str(real_script), raising=False)
        monkeypatch.setattr(builtins, "get_ipython", lambda: object(), raising=False)
        with pytest.raises(TypeError, match="interactive session"):
            check_picklable_for_isolation(_test_interactive_fn, bigometer.generators.sorted_int_list)
        monkeypatch.delattr(builtins, "get_ipython", raising=False)

        # Normal .py script with valid existing __file__ is allowed
        check_picklable_for_isolation(_test_interactive_fn, bigometer.generators.sorted_int_list)


def test_isolate_allows_real_script_main_file(tmp_path):
    script = tmp_path / "script_isolate.py"
    script.write_text(
        "import bigometer\n\n"
        "def const_len(xs):\n"
        "    return len(xs)\n\n"
        "if __name__ == '__main__':\n"
        "    r = bigometer.analyze(\n"
        "        const_len,\n"
        "        bigometer.generators.sorted_int_list,\n"
        "        sizes=[10, 20, 40],\n"
        "        repeats=1,\n"
        "        isolate=True,\n"
        "    )\n"
        "    print(r.time_complexity.value)\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    res = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=True)
    assert "O(1)" in res.stdout


def test_isolate_surfaces_worker_exception_traceback():
    from bigometer.guards import run_isolated_step

    with pytest.raises(RuntimeError, match="boom from worker") as exc_info:
        run_isolated_step(
            _raise_worker_error,
            bigometer.generators.sorted_int_list,
            n=10,
            repeats=1,
            reuse_input=False,
            memory_backend="tracemalloc",
            batch_target_seconds=0.001,
            step_timeout=5.0,
        )
    msg = str(exc_info.value)
    assert "ValueError: boom from worker" in msg
    assert "Traceback" in msg


def test_isolate_surfaces_worker_stderr_on_unexpected_exit():
    from bigometer.guards import run_isolated_step

    with pytest.raises(RuntimeError, match="exit code 2") as exc_info:
        run_isolated_step(
            _crash_with_stderr,
            bigometer.generators.sorted_int_list,
            n=10,
            repeats=1,
            reuse_input=False,
            memory_backend="tracemalloc",
            batch_target_seconds=0.001,
            step_timeout=5.0,
        )
    assert "fatal native stderr detail" in str(exc_info.value)
