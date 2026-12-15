# bigometer

[![CI](https://github.com/TushaarKD/bigometer/actions/workflows/ci.yml/badge.svg)](https://github.com/TushaarKD/bigometer/actions/workflows/ci.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

Zero-dependency empirical **Time** & **Space** Big-O complexity analyzer for Python functions.

## Features
- **Time & Space Big-O**: Measures minimum (best) runtime (`time.perf_counter`) and peak auxiliary heap memory (`tracemalloc` or stdlib OS `rss` for C extensions).
- **Zero External Dependencies**: Pure Python standard library (`>= 3.9`) with PEP 561 `py.typed` support.
- **Safe by Default**: Generates inputs outside measurement windows, enforces predictive `max_seconds` and `max_memory_mb` gates, and supports `isolate=True` subprocess hard timeouts.
- **CI & Jupyter Ready**: Includes `assert_complexity()` for `pytest` regression checks, `analyze_multi()` for multi-parameter sweeps, `_repr_html_()` for notebooks, and a `bigometer` CLI.

> [!NOTE]
> `bigometer` executes target Python callables directly in the caller's environment (or a local worker process when `isolate=True`). It is a developer benchmarking tool, not a sandbox for untrusted code.

## Installation
```bash
# Install from PyPI:
pip install bigometer

# Or directly from GitHub:
pip install git+https://github.com/TushaarKD/bigometer.git

# Or from local source:
pip install -e .
```

## Quickstart
```python
import bigometer

def double_items(nums):
    return [x * 2 for x in nums]

report = bigometer.analyze(
    double_items,
    generator=bigometer.generators.sorted_int_list,
    sizes=[100, 500, 1000, 2500, 5000],
)
print(report)
```

Example output:
```text
=== bigometer: double_items ===
Time Complexity : O(n)  (R^2=0.998, NRMSE=0.042)
Space Complexity: O(n)  (R^2=1.000, NRMSE=0.002)
```

## Compare Implementations
```python
import bigometer

def sum_builtin(nums):
    return sum(nums)

def sum_loop(nums):
    total = 0
    for x in nums:
        total += x
    return total

reports = bigometer.compare(
    [sum_builtin, sum_loop],
    generator=bigometer.generators.sorted_int_list,
    sizes=[500, 1000, 2000, 4000],
    reuse_input=True,
)
print(bigometer.format_comparison(reports))
```

> [!WARNING]
> **`reuse_input=True` is only safe for strictly non-mutating (read-only) functions.**
> Never enable `reuse_input=True` on in-place algorithms such as `list.sort()` or graph/array mutators—the first pass mutates the cached input, causing subsequent repeats to benchmark already-modified data (e.g., sorted Timsort runs) and distort both Time and Space estimates.

## CI Regression Testing (`assert_complexity`)
```python
import bigometer

def prefix_sums(nums):
    total = 0
    out = []
    for x in nums:
        total += x
        out.append(total)
    return out

def test_prefix_sums_stays_linear():
    bigometer.assert_complexity(
        prefix_sums,
        generator=bigometer.generators.sorted_int_list,
        max_time="O(n)",
        max_space="O(n)",
        sizes=[1000, 2000, 4000, 8000, 16000],
        retries=2,
    )
```

## Multi-Parameter Sweeps (`analyze_multi`)
```python
import bigometer

def sort_words(words):
    return ["".join(sorted(w)) for w in words]

report = bigometer.analyze_multi(
    sort_words,
    param_builder=bigometer.generators.word_list,
    vary_param="n",
    fixed_params={"word_len": 8},
    sizes=[200, 500, 1000, 2500, 5000],
)
print(report)
```

## CLI Usage
```bash
bigometer builtins:sorted --generator int_list --sizes 1000 2000 4000 8000 16000
```

## Empirical Caveats
- **Fast C-level `O(log n)` functions can look `O(1)`:** Micro-operations in C (such as `bisect.bisect_left` on lists) execute in nanoseconds, so constant Python call and dispatch overhead can dominate `log2(n)` comparisons across moderate sizes.
- **Use wider size spans to separate `O(n)` from `O(n log n)`:** Over narrow 4-point ranges (e.g. `500..4000`), `log2(n)` changes by only `1.33x` and small-`n` runtime thresholds (such as CPython Timsort's 256-pointer C-stack merge buffer for `n <= 512`) can introduce step changes. Prefer spans starting at `n >= 1000` or spanning `16x–64x` when distinguishing `O(n)` and `O(n log n)`.
- **`isolate=True` requires importable modules:** Because isolated steps spawn fresh worker processes, target functions and generators must be picklable and imported from a `.py` module (not lambdas, closures, or functions defined directly inside Jupyter/Colab cells).

## Development & Verification
```bash
# Windows:
.venv\Scripts\pytest.exe -v
.venv\Scripts\python.exe examples\group_anagrams_demo.py

# macOS / Linux:
.venv/bin/pytest -v
.venv/bin/python examples/group_anagrams_demo.py
```
