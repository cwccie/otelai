"""Span data structures for AI/ML tracing.

Provides a lightweight span implementation compatible with OpenTelemetry
concepts but without requiring the full OTel SDK dependency.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from otelai.attributes import STATUS_ERROR, STATUS_OK, STATUS_UNSET

logger = logging.getLogger(__name__)


class SpanKind(Enum):
    """Classification of AI operation types."""

    LLM_CALL = "llm_call"
    RAG_RETRIEVAL = "rag_retrieval"
    AGENT_DECISION = "agent_decision"
    EMBEDDING = "embedding"
    TOOL_CALL = "tool_call"
    CHAIN = "chain"
    INTERNAL = "internal"


@dataclass
class SpanEvent:
    """An event recorded during a span's lifetime."""

    name: str
    timestamp: float = field(default_factory=time.time)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SpanStatus:
    """Status of a completed span."""

    code: str = STATUS_UNSET
    message: str = ""

    @classmethod
    def ok(cls, message: str = "") -> SpanStatus:
        return cls(code=STATUS_OK, message=message)

    @classmethod
    def error(cls, message: str = "") -> SpanStatus:
        return cls(code=STATUS_ERROR, message=message)


def _generate_id() -> str:
    """Generate a random hex ID suitable for trace/span identifiers."""
    return uuid.uuid4().hex


@dataclass
class Span:
    """A single unit of work in an AI/ML trace.

    Attributes:
        trace_id: Unique identifier for the entire trace.
        span_id: Unique identifier for this span.
        parent_id: Span ID of the parent span, if any.
        name: Human-readable name of the operation.
        kind: Classification of the operation type.
        start_time: Unix timestamp when the span started.
        end_time: Unix timestamp when the span ended (None if still active).
        attributes: Key-value pairs describing the operation.
        events: Ordered list of events that occurred during the span.
        status: Final status of the span.
    """

    trace_id: str = field(default_factory=_generate_id)
    span_id: str = field(default_factory=_generate_id)
    parent_id: Optional[str] = None
    name: str = ""
    kind: SpanKind = SpanKind.INTERNAL
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[SpanEvent] = field(default_factory=list)
    status: SpanStatus = field(default_factory=SpanStatus)

    @property
    def duration_ms(self) -> Optional[float]:
        """Duration in milliseconds, or None if span is still active."""
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000

    @property
    def is_active(self) -> bool:
        """Whether the span has not yet been ended."""
        return self.end_time is None

    def set_attribute(self, key: str, value: Any) -> None:
        """Set a single attribute on this span."""
        self.attributes[key] = value

    def set_attributes(self, attrs: Dict[str, Any]) -> None:
        """Set multiple attributes on this span."""
        self.attributes.update(attrs)

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        """Record an event during this span."""
        event = SpanEvent(name=name, attributes=attributes or {})
        self.events.append(event)
        logger.debug("Span %s: event '%s' recorded", self.span_id[:8], name)

    def set_status(self, code: str, message: str = "") -> None:
        """Set the final status of this span."""
        self.status = SpanStatus(code=code, message=message)

    def end(self, end_time: Optional[float] = None) -> None:
        """Mark this span as ended."""
        if self.end_time is not None:
            logger.warning("Span %s already ended", self.span_id[:8])
            return
        self.end_time = end_time or time.time()
        logger.debug(
            "Span %s ended: %s (%.1fms)",
            self.span_id[:8],
            self.name,
            self.duration_ms or 0,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize span to a dictionary (OTLP-compatible structure)."""
        result: Dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": self.name,
            "kind": self.kind.value,
            "startTimeUnixNano": int(self.start_time * 1e9),
            "attributes": [
                {"key": k, "value": _serialize_value(v)}
                for k, v in self.attributes.items()
            ],
            "events": [
                {
                    "name": e.name,
                    "timeUnixNano": int(e.timestamp * 1e9),
                    "attributes": [
                        {"key": k, "value": _serialize_value(v)}
                        for k, v in e.attributes.items()
                    ],
                }
                for e in self.events
            ],
            "status": {
                "code": self.status.code,
                "message": self.status.message,
            },
        }
        if self.parent_id:
            result["parentSpanId"] = self.parent_id
        if self.end_time is not None:
            result["endTimeUnixNano"] = int(self.end_time * 1e9)
        return result


def _serialize_value(value: Any) -> Dict[str, Any]:
    """Serialize a value into OTLP attribute value format."""
    if isinstance(value, bool):
        return {"boolValue": value}
    elif isinstance(value, int):
        return {"intValue": value}
    elif isinstance(value, float):
        return {"doubleValue": value}
    elif isinstance(value, str):
        return {"stringValue": value}
    elif isinstance(value, (list, tuple)):
        return {
            "arrayValue": {
                "values": [_serialize_value(v) for v in value]
            }
        }
    else:
        return {"stringValue": str(value)}
