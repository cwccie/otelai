"""Lightweight AI tracer for recording spans of AI/ML operations.

Provides a span-based tracing abstraction that can export to
OpenTelemetry-compatible formats without requiring the full OTel SDK.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional

from otelai.attributes import STATUS_ERROR, STATUS_OK
from otelai.spans import Span, SpanKind, _generate_id

logger = logging.getLogger(__name__)


class AITracer:
    """A lightweight tracer for AI/ML operations.

    Records spans representing LLM calls, RAG retrievals, agent decisions,
    and other AI operations. Thread-safe.

    Example::

        tracer = AITracer(service_name="my-ai-app")

        with tracer.span("llm_call", kind=SpanKind.LLM_CALL,
                         attributes={"ai.model.name": "gpt-4"}) as span:
            result = call_llm(prompt)
            span.set_attribute("ai.completion.tokens", result.tokens)

        traces = tracer.get_completed_spans()
    """

    def __init__(
        self,
        service_name: str = "otelai",
        default_trace_id: Optional[str] = None,
    ) -> None:
        self.service_name = service_name
        self._default_trace_id = default_trace_id
        self._completed_spans: List[Span] = []
        self._active_spans: Dict[str, Span] = {}
        self._lock = threading.Lock()
        self._context = threading.local()
        self._exporters: List[Any] = []
        logger.info("AITracer initialized: service=%s", service_name)

    def _current_parent_id(self) -> Optional[str]:
        """Get the span_id of the currently active span in this context."""
        stack = getattr(self._context, "span_stack", [])
        if stack:
            return stack[-1].span_id
        return None

    def _current_trace_id(self) -> str:
        """Get the trace_id from the current context or generate a new one."""
        stack = getattr(self._context, "span_stack", [])
        if stack:
            return stack[0].trace_id
        return self._default_trace_id or _generate_id()

    def add_exporter(self, exporter: Any) -> None:
        """Register an exporter to receive completed spans."""
        self._exporters.append(exporter)

    def start_span(
        self,
        name: str,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Optional[Dict[str, Any]] = None,
        trace_id: Optional[str] = None,
        parent_id: Optional[str] = None,
    ) -> Span:
        """Start a new span.

        Args:
            name: Human-readable name for the operation.
            kind: Classification of the AI operation type.
            attributes: Initial key-value attributes.
            trace_id: Explicit trace ID (auto-generated if not provided).
            parent_id: Explicit parent span ID (auto-detected from context if not provided).

        Returns:
            A new active Span instance.
        """
        resolved_parent = parent_id or self._current_parent_id()
        resolved_trace = trace_id or self._current_trace_id()

        span = Span(
            trace_id=resolved_trace,
            span_id=_generate_id(),
            parent_id=resolved_parent,
            name=name,
            kind=kind,
            start_time=time.time(),
            attributes=dict(attributes) if attributes else {},
        )

        with self._lock:
            self._active_spans[span.span_id] = span

        logger.debug("Started span: %s (%s) [%s]", name, kind.value, span.span_id[:8])
        return span

    def end_span(
        self,
        span: Span,
        status: Optional[str] = None,
        output_attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        """End a span and record it.

        Args:
            span: The span to end.
            status: Final status code ("ok" or "error").
            output_attributes: Additional attributes to set before ending.
        """
        if output_attributes:
            span.set_attributes(output_attributes)

        if status:
            span.set_status(status)

        span.end()

        with self._lock:
            self._active_spans.pop(span.span_id, None)
            self._completed_spans.append(span)

        # Export to registered exporters
        for exporter in self._exporters:
            try:
                exporter.export_span(span)
            except Exception:
                logger.exception("Exporter %s failed for span %s", exporter, span.span_id[:8])

        logger.debug(
            "Ended span: %s (%.1fms) status=%s",
            span.name,
            span.duration_ms or 0,
            span.status.code,
        )

    @contextmanager
    def span(
        self,
        name: str,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Generator[Span, None, None]:
        """Context manager for tracing an operation.

        Automatically starts and ends the span, sets status based on
        whether an exception occurred, and maintains parent context.

        Example::

            with tracer.span("embedding", kind=SpanKind.EMBEDDING) as s:
                vectors = embed(texts)
                s.set_attribute("ai.embedding.dimensions", 1536)
        """
        active_span = self.start_span(name, kind=kind, attributes=attributes)

        # Push onto context stack for parent tracking
        if not hasattr(self._context, "span_stack"):
            self._context.span_stack = []
        self._context.span_stack.append(active_span)

        try:
            yield active_span
            if active_span.status.code == "unset":
                active_span.set_status(STATUS_OK)
        except Exception as exc:
            active_span.set_status(STATUS_ERROR, message=str(exc))
            active_span.add_event("exception", {"exception.message": str(exc)})
            raise
        finally:
            self._context.span_stack.pop()
            self.end_span(active_span)

    def get_completed_spans(self) -> List[Span]:
        """Return a copy of all completed spans."""
        with self._lock:
            return list(self._completed_spans)

    def get_active_spans(self) -> List[Span]:
        """Return a copy of all currently active spans."""
        with self._lock:
            return list(self._active_spans.values())

    def clear(self) -> None:
        """Clear all recorded spans."""
        with self._lock:
            self._completed_spans.clear()
            self._active_spans.clear()

    def get_traces(self) -> Dict[str, List[Span]]:
        """Group completed spans by trace_id."""
        traces: Dict[str, List[Span]] = {}
        with self._lock:
            for span in self._completed_spans:
                traces.setdefault(span.trace_id, []).append(span)
        return traces


# Module-level default tracer instance
_default_tracer: Optional[AITracer] = None
_tracer_lock = threading.Lock()


def get_tracer(service_name: str = "otelai") -> AITracer:
    """Get or create the default global tracer.

    Args:
        service_name: Service name for the tracer (used on first call).

    Returns:
        The global AITracer instance.
    """
    global _default_tracer
    with _tracer_lock:
        if _default_tracer is None:
            _default_tracer = AITracer(service_name=service_name)
        return _default_tracer


def reset_default_tracer() -> None:
    """Reset the default global tracer. Mainly used in testing."""
    global _default_tracer
    with _tracer_lock:
        _default_tracer = None
