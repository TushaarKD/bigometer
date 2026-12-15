"""Human-readable terminal, Markdown, and Jupyter HTML formatters."""

from __future__ import annotations

import html
import json
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from bigometer.profiler_types import ComplexityReport


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _fmt_fit_line(label: str, complexity_val: str, fit, ambig) -> str:
    if fit is None:
        return f"{label}: {complexity_val}"
    ambig_note = f" ~ {ambig.value} [low confidence]" if ambig else ""
    return f"{label}: {complexity_val}{ambig_note}  (R^2={fit.r_squared:.3f}, NRMSE={fit.nrmse:.3f})"


def format_report(report: ComplexityReport) -> str:
    """Format a single ComplexityReport as a clean terminal table."""
    lines = [
        f"=== bigometer: {report.name} ===",
        _fmt_fit_line("Time Complexity ", report.time_complexity.value, report.time_fit, report.time_ambiguous_with),
        _fmt_fit_line("Space Complexity", report.space_complexity.value, report.space_fit, report.space_ambiguous_with),
    ]
    if report.stopped_early and report.stop_reason:
        lines.append(f"Stopped Early: {report.stop_reason}")
    for w in report.warnings:
        lines.append(f"Warning: {w}")

    if report.measurements:
        lines.append("")
        lines.append(f"{'n':>10} | {'Time (ms)':>12} | {'Peak Memory':>12} | {'Loops':>6}")
        lines.append("-" * 49)
        for m in report.measurements:
            lines.append(
                f"{m.n:>10} | {m.time_seconds * 1000:>12.4f} | {_fmt_bytes(m.peak_bytes):>12} | {m.loops:>6}"
            )
    return "\n".join(lines)


def _fmt_html_metrics(fit: Any) -> str:
    if fit is None:
        return "R&sup2;=n/a, NRMSE=n/a"
    return f"R&sup2;={fit.r_squared:.3f}, NRMSE={fit.nrmse:.3f}"


def format_report_html(report: ComplexityReport) -> str:
    """Format a single ComplexityReport as an HTML table for Jupyter notebooks."""
    name = html.escape(report.name)
    rows = "".join(
        f"<tr><td>{m.n}</td><td>{m.time_seconds * 1000:.4f} ms</td><td>{_fmt_bytes(m.peak_bytes)}</td><td>{m.loops}</td></tr>"
        for m in report.measurements
    )
    time_metrics = _fmt_html_metrics(report.time_fit)
    space_metrics = _fmt_html_metrics(report.space_fit)
    time_ambig = f" ~ {report.time_ambiguous_with.value} [low confidence]" if report.time_ambiguous_with else ""
    space_ambig = f" ~ {report.space_ambiguous_with.value} [low confidence]" if report.space_ambiguous_with else ""

    notes: list[str] = []
    if report.stopped_early and report.stop_reason:
        notes.append(f"<p><em>Stopped early: {html.escape(report.stop_reason)}</em></p>")
    for w in report.warnings:
        notes.append(f"<p><em>Warning: {html.escape(w)}</em></p>")

    return (
        f"<div>"
        f"<h4>bigometer: <code>{name}</code></h4>"
        f"<p><strong>Time:</strong> {report.time_complexity.value}{time_ambig} ({time_metrics}) &nbsp;|&nbsp; "
        f"<strong>Space:</strong> {report.space_complexity.value}{space_ambig} ({space_metrics})</p>"
        f"{''.join(notes)}"
        f"<table><thead><tr><th>n</th><th>Min Time</th><th>Peak Memory</th><th>Loops</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        f"</div>"
    )


def report_to_dict(report: ComplexityReport) -> dict[str, Any]:
    """Serialize a ComplexityReport into a JSON-friendly dictionary."""
    return {
        "name": report.name,
        "time_complexity": report.time_complexity.value,
        "space_complexity": report.space_complexity.value,
        "time_ambiguous_with": report.time_ambiguous_with.value if report.time_ambiguous_with else None,
        "space_ambiguous_with": report.space_ambiguous_with.value if report.space_ambiguous_with else None,
        "time_r_squared": report.time_fit.r_squared if report.time_fit else None,
        "time_nrmse": report.time_fit.nrmse if report.time_fit else None,
        "space_r_squared": report.space_fit.r_squared if report.space_fit else None,
        "space_nrmse": report.space_fit.nrmse if report.space_fit else None,
        "stopped_early": report.stopped_early,
        "stop_reason": report.stop_reason,
        "warnings": list(report.warnings),
        "measurements": [
            {
                "n": m.n,
                "time_seconds": m.time_seconds,
                "peak_bytes": m.peak_bytes,
                "input_bytes": m.input_bytes,
                "loops": m.loops,
            }
            for m in report.measurements
        ],
    }


def format_report_markdown(report: ComplexityReport) -> str:
    """Format a single ComplexityReport as GitHub-flavored Markdown."""
    time_r2 = f"{report.time_fit.r_squared:.3f}" if report.time_fit else "n/a"
    space_r2 = f"{report.space_fit.r_squared:.3f}" if report.space_fit else "n/a"
    time_ambig = f" ~ `{report.time_ambiguous_with.value}`" if report.time_ambiguous_with else ""
    space_ambig = f" ~ `{report.space_ambiguous_with.value}`" if report.space_ambiguous_with else ""

    lines = [
        f"### `bigometer`: `{report.name}`",
        "",
        f"- **Time Complexity:** `{report.time_complexity.value}`{time_ambig} (R² = {time_r2})",
        f"- **Space Complexity:** `{report.space_complexity.value}`{space_ambig} (R² = {space_r2})",
    ]
    if report.stopped_early and report.stop_reason:
        lines.append(f"- **Stopped Early:** {report.stop_reason}")
    for w in report.warnings:
        lines.append(f"- **Warning:** {w}")

    if report.measurements:
        lines.extend(
            [
                "",
                "| `n` | Min Time (ms) | Peak Memory | Loops |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for m in report.measurements:
            lines.append(
                f"| {m.n} | {m.time_seconds * 1000:.4f} | {_fmt_bytes(m.peak_bytes)} | {m.loops} |"
            )
    return "\n".join(lines)


def format_comparison(reports: Sequence[ComplexityReport], fmt: str = "text") -> str:
    """Format multiple ComplexityReports side by side ('text', 'markdown', or 'json')."""
    if fmt == "json":
        return json.dumps([report_to_dict(r) for r in reports], indent=2)

    if not reports:
        return "No reports to compare."

    if fmt == "markdown":
        lines = [
            "| Function | Time | Space | Max `n` Time (ms) | Max `n` Peak |",
            "| :--- | :--- | :--- | ---: | ---: |",
        ]
        for r in reports:
            if r.measurements:
                last = r.measurements[-1]
                t_str = f"{last.time_seconds * 1000:.4f}"
                m_str = _fmt_bytes(last.peak_bytes)
            else:
                t_str = "n/a"
                m_str = "n/a"
            lines.append(
                f"| `{r.name}` | `{r.time_complexity.value}` | `{r.space_complexity.value}` | {t_str} | {m_str} |"
            )
        return "\n".join(lines)

    if fmt != "text":
        raise ValueError("fmt must be 'text', 'markdown', or 'json'.")

    name_w = max(20, min(48, max(len(r.name) for r in reports)))
    header = f"{'Function':<{name_w}} | {'Time':<14} | {'Space':<14} | {'Max n Time (ms)':>15} | {'Max n Peak':>12}"
    sep = "-" * len(header)
    lines = [header, sep]
    for r in reports:
        disp_name = r.name if len(r.name) <= name_w else f"{r.name[: name_w - 3]}..."
        if r.measurements:
            last = r.measurements[-1]
            t_str = f"{last.time_seconds * 1000:>15.4f}"
            m_str = f"{_fmt_bytes(last.peak_bytes):>12}"
        else:
            t_str = f"{'n/a':>15}"
            m_str = f"{'n/a':>12}"
        lines.append(
            f"{disp_name:<{name_w}} | {r.time_complexity.value:<14} | {r.space_complexity.value:<14} | {t_str} | {m_str}"
        )
    return "\n".join(lines)
