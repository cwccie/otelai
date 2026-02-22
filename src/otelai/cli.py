"""CLI for otelai — view and analyze AI trace files.

Provides commands for inspecting trace data exported by otelai exporters.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import click

logger = logging.getLogger(__name__)


def _load_jsonl(filepath: str) -> List[Dict[str, Any]]:
    """Load spans from a JSONL trace file."""
    spans: List[Dict[str, Any]] = []
    path = Path(filepath)
    if not path.exists():
        click.echo(f"Error: file not found: {filepath}", err=True)
        sys.exit(1)

    with open(path, "r") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                spans.append(json.loads(line))
            except json.JSONDecodeError:
                click.echo(f"Warning: skipping malformed line {lineno}", err=True)
    return spans


def _nano_to_ms(nano: int) -> float:
    """Convert nanoseconds to milliseconds."""
    return nano / 1_000_000


def _format_duration(start_nano: int, end_nano: int) -> str:
    """Format duration from start/end nanosecond timestamps."""
    if not end_nano:
        return "active"
    ms = _nano_to_ms(end_nano - start_nano)
    if ms < 1000:
        return f"{ms:.1f}ms"
    return f"{ms / 1000:.2f}s"


def _get_attr(span: Dict[str, Any], key: str) -> Any:
    """Extract an attribute value from an OTLP span dict."""
    for attr in span.get("attributes", []):
        if attr.get("key") == key:
            val = attr.get("value", {})
            for vtype in ("stringValue", "intValue", "doubleValue", "boolValue"):
                if vtype in val:
                    return val[vtype]
    return None


@click.group()
@click.version_option(version="0.1.0", prog_name="otelai")
def cli() -> None:
    """otelai — OpenTelemetry-compatible AI/ML trace analysis."""
    pass


@cli.command()
@click.argument("trace_file")
@click.option("--verbose", "-v", is_flag=True, help="Show all attributes")
@click.option("--kind", "-k", type=str, default=None, help="Filter by span kind")
def view(trace_file: str, verbose: bool, kind: str) -> None:
    """View spans from a trace file.

    TRACE_FILE should be a JSONL file produced by FileExporter.
    """
    spans = _load_jsonl(trace_file)

    if kind:
        spans = [s for s in spans if s.get("kind") == kind]

    if not spans:
        click.echo("No spans found.")
        return

    # Group by trace
    traces: Dict[str, List[Dict[str, Any]]] = {}
    for span in spans:
        tid = span.get("traceId", "unknown")
        traces.setdefault(tid, []).append(span)

    for trace_id, trace_spans in traces.items():
        click.echo(f"\nTrace {trace_id[:16]}... ({len(trace_spans)} spans)")
        click.echo("-" * 60)

        for span in sorted(trace_spans, key=lambda s: s.get("startTimeUnixNano", 0)):
            status = span.get("status", {}).get("code", "unset")
            icon = "[OK]" if status == "ok" else "[ERR]" if status == "error" else "[--]"

            start = span.get("startTimeUnixNano", 0)
            end = span.get("endTimeUnixNano", 0)
            duration = _format_duration(start, end)

            name = span.get("name", "?")
            span_kind = span.get("kind", "?")
            model = _get_attr(span, "ai.model.name") or ""
            tokens = _get_attr(span, "ai.total.tokens") or ""

            line = f"  {icon} [{span_kind}] {name} ({duration})"
            if model:
                line += f" model={model}"
            if tokens:
                line += f" tokens={tokens}"

            click.echo(line)

            if verbose:
                for attr in span.get("attributes", []):
                    key = attr.get("key", "")
                    val = attr.get("value", {})
                    val_str = str(list(val.values())[0]) if val else "?"
                    click.echo(f"    {key}: {val_str}")

    click.echo(f"\nTotal: {len(spans)} spans across {len(traces)} traces")


@cli.command()
@click.argument("trace_file")
@click.option("--json-output", "-j", is_flag=True, help="Output as JSON")
def stats(trace_file: str, json_output: bool) -> None:
    """Show aggregate statistics for a trace file.

    TRACE_FILE should be a JSONL file produced by FileExporter.
    """
    spans = _load_jsonl(trace_file)

    if not spans:
        click.echo("No spans found.")
        return

    # Compute stats
    total = len(spans)
    kinds: Dict[str, int] = {}
    models: Dict[str, int] = {}
    total_tokens = 0
    total_prompt = 0
    total_completion = 0
    errors = 0
    latencies: List[float] = []

    for span in spans:
        # Kind counts
        k = span.get("kind", "unknown")
        kinds[k] = kinds.get(k, 0) + 1

        # Model counts
        model = _get_attr(span, "ai.model.name")
        if model:
            models[model] = models.get(model, 0) + 1

        # Tokens
        pt = _get_attr(span, "ai.prompt.tokens")
        ct = _get_attr(span, "ai.completion.tokens")
        tt = _get_attr(span, "ai.total.tokens")
        if pt:
            total_prompt += int(pt)
        if ct:
            total_completion += int(ct)
        if tt:
            total_tokens += int(tt)

        # Errors
        if span.get("status", {}).get("code") == "error":
            errors += 1

        # Latency
        start = span.get("startTimeUnixNano", 0)
        end = span.get("endTimeUnixNano", 0)
        if start and end:
            latencies.append(_nano_to_ms(end - start))

    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    max_latency = max(latencies) if latencies else 0
    min_latency = min(latencies) if latencies else 0

    result = {
        "total_spans": total,
        "spans_by_kind": kinds,
        "spans_by_model": models,
        "total_tokens": total_tokens,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "errors": errors,
        "error_rate": round(errors / total, 4) if total > 0 else 0,
        "avg_latency_ms": round(avg_latency, 2),
        "max_latency_ms": round(max_latency, 2),
        "min_latency_ms": round(min_latency, 2),
    }

    if json_output:
        click.echo(json.dumps(result, indent=2))
    else:
        click.echo(f"Total spans: {total}")
        click.echo(f"Errors: {errors} ({result['error_rate'] * 100:.1f}%)")
        click.echo("\nSpans by kind:")
        for k, v in sorted(kinds.items()):
            click.echo(f"  {k}: {v}")
        if models:
            click.echo("\nSpans by model:")
            for m, v in sorted(models.items()):
                click.echo(f"  {m}: {v}")
        token_msg = f"{total_tokens} total ({total_prompt} prompt"
        click.echo(f"\nTokens: {token_msg} + {total_completion} completion)")
        latency_msg = f"avg={avg_latency:.1f}ms, min={min_latency:.1f}ms, max={max_latency:.1f}ms"
        click.echo(f"Latency: {latency_msg}")
