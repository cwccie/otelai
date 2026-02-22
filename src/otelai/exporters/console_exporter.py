"""Console exporter for AI traces.

Pretty-prints trace spans to the console for development
and debugging purposes.
"""

from __future__ import annotations

import logging
import sys
from typing import IO, Dict, List, Optional

from otelai.attributes import (
    AI_MODEL_NAME,
    AI_TOTAL_TOKENS,
)
from otelai.spans import Span

logger = logging.getLogger(__name__)


class ConsoleExporter:
    """Pretty-print spans to console output.

    Example::

        exporter = ConsoleExporter(colorize=True)
        tracer.add_exporter(exporter)
        # Spans will be printed as they complete
    """

    def __init__(
        self,
        output: Optional[IO[str]] = None,
        colorize: bool = False,
        verbose: bool = False,
    ) -> None:
        self.output = output or sys.stdout
        self.colorize = colorize
        self.verbose = verbose

    def export_span(self, span: Span) -> None:
        """Export a single span to console."""
        self.output.write(self._format_span(span) + "\n")
        self.output.flush()

    def export(self, spans: List[Span]) -> str:
        """Export spans and return the formatted string.

        Args:
            spans: List of completed spans.

        Returns:
            Formatted string representation of all spans.
        """
        lines: List[str] = []
        # Group by trace
        traces: Dict[str, List[Span]] = {}
        for span in spans:
            traces.setdefault(span.trace_id, []).append(span)

        for trace_id, trace_spans in traces.items():
            lines.append(self._format_trace_header(trace_id, trace_spans))
            for span in sorted(trace_spans, key=lambda s: s.start_time):
                lines.append(self._format_span(span, indent=2))
            lines.append("")

        output = "\n".join(lines)
        self.output.write(output + "\n")
        self.output.flush()
        return output

    def _format_trace_header(self, trace_id: str, spans: List[Span]) -> str:
        """Format a trace header line."""
        total_ms = 0.0
        for s in spans:
            if s.duration_ms:
                total_ms += s.duration_ms
        header = f"Trace {trace_id[:16]}... ({len(spans)} spans, {total_ms:.1f}ms total)"
        if self.colorize:
            header = f"\033[1;36m{header}\033[0m"
        return header

    def _format_span(self, span: Span, indent: int = 0) -> str:
        """Format a single span for display."""
        prefix = " " * indent
        duration = f"{span.duration_ms:.1f}ms" if span.duration_ms is not None else "active"
        status_icon = self._status_icon(span.status.code)

        line = f"{prefix}{status_icon} [{span.kind.value}] {span.name} ({duration})"

        if self.colorize:
            color = "\033[32m" if span.status.code == "ok" else "\033[31m"
            reset = "\033[0m"
            kind_str = f"[{span.kind.value}] {span.name} ({duration})"
            line = f"{prefix}{color}{status_icon}{reset} {kind_str}"
        # Add key attributes inline
        model = span.attributes.get(AI_MODEL_NAME)
        if model:
            line += f" model={model}"

        tokens = span.attributes.get(AI_TOTAL_TOKENS)
        if tokens:
            line += f" tokens={tokens}"

        if self.verbose:
            for key, val in span.attributes.items():
                if key not in (AI_MODEL_NAME, AI_TOTAL_TOKENS):
                    line += f"\n{prefix}  {key}: {val}"

            for event in span.events:
                line += f"\n{prefix}  event: {event.name}"
                for ek, ev in event.attributes.items():
                    line += f" {ek}={ev}"

        return line

    @staticmethod
    def _status_icon(status_code: str) -> str:
        """Return a status indicator character."""
        if status_code == "ok":
            return "[OK]"
        elif status_code == "error":
            return "[ERR]"
        return "[--]"
