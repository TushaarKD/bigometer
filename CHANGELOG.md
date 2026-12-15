# Changelog

All notable changes to `bigometer` will be documented in this file.

## [1.0.1] - 2026-12-15

### Fixed
- Applied the interactive `__main__` validation for `isolate=True` across all platforms (including Linux/Colab/Jupyter), preventing silent crashes when functions defined in notebook cells or REPLs cannot be imported by spawned worker processes, while preserving support for `.py` scripts with a valid `__file__`.
- Surfaced isolated worker tracebacks and captured `stderr` output in `RuntimeError` messages instead of failing with only `exit code 1`.
- Included `NRMSE` alongside `R²` in Jupyter `_repr_html_()` output (`format_report_html()`) to match plain-text `print(report)`.
- Raised `_fit_ols()` relative weight floor from `0.05 * mean_y` to `0.10 * mean_y` so fast small-`n` L1-cache runs cannot over-weight the slope and push `O(n log n)` fits into `O(n^2)` (observed on Windows Python 3.13 CI).

### Documentation
- Added `assert_complexity()` (`pytest`) and `analyze_multi()` usage examples, a warning that `reuse_input=True` is only safe for non-mutating functions, and an Empirical Caveats section to `README.md`.

## [1.0.0] - 2026-12-07

### Changed
- Promoted `bigometer` to stable `1.0.0` release (`Development Status :: 5 - Production/Stable`) on PyPI (`pip install bigometer`).
- Verified 15/15 GitHub Actions CI matrix across Linux, Windows, and macOS (Python 3.9–3.13).

## [0.1.0] - 2026-12-07

### Added
- Empirical Time (`time.perf_counter`) and Space (`tracemalloc` + stdlib OS `rss`) Big-O profiler (`analyze`, `compare`, `analyze_multi`).
- Constrained OLS ($a \ge 0, b \ge 0$) curve fitting with parsimony tie-breaking, ambiguity margin detection, and `INDETERMINATE` fallback.
- Predictive CPU (`repeats * loops + 1`) and combined RAM (`input_bytes + peak_bytes`) circuit breakers, plus optional `isolate=True` subprocess hard timeouts.
- Distribution-tagged built-in generators (`int_list`, `sorted_int_list`, `reversed_int_list`, `nearly_sorted_int_list`, `random_string`, `word_list`, `matrix`, `graph_adj_list`, `binary_tree`).
- Flake-resistant CI bound helper `assert_complexity()`.
- Terminal, Jupyter HTML (`_repr_html_`), Markdown (`to_markdown()`), and JSON (`to_dict()`, `to_json()`) reporters.
- Multi-target CLI (`bigometer target1 [target2 ...] --format text|markdown|json`).
