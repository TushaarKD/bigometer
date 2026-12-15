# bigometer — Project Architecture & Memory

## Overview
`bigometer` is a zero-dependency Python package that empirically estimates both **Time** and **Space** Big-O complexity of Python callables across increasing input sizes $N$.

## Package Layout (`src/bigometer/`)
- `scaler.py`: Adaptive size schedule (`build_adaptive_sizes`) and conditional `n <= 32` probe filtering.
- `sampler.py`: Time-bounded CPU warmup, clock-calibrated batching, `try/finally` GC isolation, `tracemalloc` and stdlib `rss` backends.
- `guards.py`: `async def` validation, predictive CPU/RAM gates, `RecursionError` handling, and optional `isolate=True` subprocess worker.
- `complexity.py`: `ComplexityClass`, `FitResult`, difference-ratio diagnostics, BIC, and `fit_complexity()` with 15% ambiguity reporting.
- `profiler_types.py`: `SizeMeasurement` and `ComplexityReport` dataclasses (`to_dict`, `to_markdown`, `to_json`, `_repr_html_`).
- `profiler.py`: Public `analyze()`, `analyze_multi()` (via picklable `_SweepGenerator`), and `compare()` entry points.
- `assertions.py`: Flake-resistant CI `assert_complexity()` guard.
- `generators.py`: Distribution-tagged built-in input generators (`int_list`, `sorted_int_list`, `reversed_int_list`, `nearly_sorted_int_list`, `random_string`, `word_list`, `matrix`, `graph_adj_list`, `binary_tree`).
- `reporter.py`: Terminal tables, Markdown/JSON exports, comparison tables (`text`/`markdown`/`json`), and Jupyter HTML (`_repr_html_`).
- `cli.py`: Multi-target CLI wrapper (`bigometer` / `python -m bigometer`) with `--format`, `--version`, and local cwd import support.

## Design Invariants
1. **Zero external runtime dependencies**: Standard library only (`time`, `tracemalloc`, `math`, `statistics`, `random`, `argparse`, `importlib`).
2. **Safe execution**: Input generation happens outside timing and memory-peak windows; predictive CPU (`repeats * loops + 1`) and combined RAM (`input_bytes + peak_bytes`) gates plus `isolate=True` hard timeouts prevent hangs and OOMs.
3. **Physical OLS constraints**: `_fit_ols()` uses Relative Weighted OLS (`a >= 0, b >= 0`, `w_i = 1 / max(y_i, 0.10 * mean_y)^2`) with `0.030` tier parsimony so neither small-`n` dips nor noisy `n_max` spikes hijack curve fits, and `min(samples)` rejects positive OS jitter spikes.
4. **Never infer Big-O from < 3 valid points**: Return `ComplexityClass.INDETERMINATE` cleanly, and fail `assert_complexity()` unless `allow_indeterminate=True`.
