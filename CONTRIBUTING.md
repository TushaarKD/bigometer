# Contributing to `bigometer`

Thank you for your interest in contributing to `bigometer`!

## Development Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\pip.exe install -e ".[dev]"
# macOS / Linux:
.venv/bin/pip install -e ".[dev]"
```

## Running Tests
```bash
pytest -v
```

## Coding Standards
- **Zero external runtime dependencies**: Keep `src/bigometer/` strictly pure Python standard library (`>= 3.9`).
- **Type safety**: Maintain full type annotations (PEP 561 `py.typed` is included).
- **Calibration**: Any change to `complexity.py` or `sampler.py` must pass `tests/test_calibration.py`.
