# Changelog

All notable changes to `bigometer` will be documented in this file.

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
