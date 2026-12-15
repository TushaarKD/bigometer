"""Command-line interface for bigometer."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from typing import Any, Callable

from bigometer import __version__
from bigometer.generators import GENERATOR_REGISTRY
from bigometer.profiler import analyze, compare
from bigometer.reporter import format_comparison


def _load_target(target: str) -> Callable[[Any], Any]:
    if ":" not in target:
        raise ValueError("Target must be in 'module.path:function_name' format.")
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    module_name, attr_name = target.split(":", 1)
    module = importlib.import_module(module_name)
    obj = module
    for part in attr_name.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Loaded target '{target}' is not callable.")
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bigometer",
        description="Estimate empirical Time and Space Big-O complexity of a Python function.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "targets",
        nargs="+",
        help="One or more target callables in 'module:function' format (multiple triggers comparison mode).",
    )
    parser.add_argument(
        "--generator",
        choices=sorted(GENERATOR_REGISTRY.keys()),
        default="int_list",
        help="Built-in input generator (default: int_list).",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=None,
        help="Space-separated input sizes (at least 3). If omitted, uses adaptive scaling.",
    )
    parser.add_argument("--repeats", type=int, default=5, help="Repeats per size (default: 5).")
    parser.add_argument("--max-seconds", type=float, default=5.0, help="CPU time budget in seconds (default: 5.0).")
    parser.add_argument("--max-memory-mb", type=float, default=512.0, help="RAM limit in MB (default: 512.0).")
    parser.add_argument("--max-n", type=int, default=65_536, help="Max adaptive n (default: 65536).")
    parser.add_argument(
        "--reuse-input",
        action="store_true",
        help="Share input across batched calls (safe ONLY for non-mutating functions).",
    )
    parser.add_argument(
        "--memory-backend",
        choices=["tracemalloc", "rss"],
        default="tracemalloc",
        help="Memory profiler backend (default: tracemalloc).",
    )
    parser.add_argument("--isolate", action="store_true", help="Run each size in an isolated subprocess.")
    parser.add_argument("--step-timeout", type=float, default=5.0, help="Hard per-step timeout when --isolate is used (default: 5.0).")
    parser.add_argument(
        "--format",
        choices=["text", "markdown", "json"],
        default="text",
        help="Output format (default: text).",
    )

    args = parser.parse_args(argv)
    funcs = [_load_target(t) for t in args.targets]
    gen = GENERATOR_REGISTRY[args.generator]
    run_kwargs = dict(
        sizes=args.sizes,
        repeats=args.repeats,
        max_seconds=args.max_seconds,
        max_memory_mb=args.max_memory_mb,
        max_n=args.max_n,
        reuse_input=args.reuse_input,
        memory_backend=args.memory_backend,
        isolate=args.isolate,
        step_timeout=args.step_timeout,
    )

    if len(funcs) == 1:
        report = analyze(funcs[0], gen, **run_kwargs)
        if args.format == "markdown":
            print(report.to_markdown())
        elif args.format == "json":
            print(report.to_json())
        else:
            print(report)
    else:
        reports = compare(funcs, gen, **run_kwargs)
        print(format_comparison(reports, fmt=args.format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
