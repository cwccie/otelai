"""JSON exporter for AI traces.

Exports spans in an OTLP-compatible JSON structure that can be
imported by OpenTelemetry collectors or visualization tools.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from otelai.spans import Span

logger = logging.getLogger(__name__)


class JsonExporter:
    """Export spans to JSON in OTLP-compatible format.

    Example::

        exporter = JsonExporter(service_name="my-app")
        json_str = exporter.export(spans)
        # or register with tracer for automatic export
        tracer.add_exporter(exporter)
    """

    def __init__(self, service_name: str = "otelai") -> None:
        self.service_name = service_name
        self._buffer: List[Dict[str, Any]] = []

    def export_span(self, span: Span) -> None:
        """Export a single span (called automatically by tracer)."""
        self._buffer.append(span.to_dict())

    def export(self, spans: List[Span]) -> str:
        """Export a list of spans to a JSON string.

        Args:
            spans: List of completed spans to export.

        Returns:
            JSON string in OTLP-compatible format.
        """
        return json.dumps(self._build_export_data(spans), indent=2)

    def export_to_dict(self, spans: List[Span]) -> Dict[str, Any]:
        """Export spans to a dictionary.

        Args:
            spans: List of completed spans to export.

        Returns:
            Dictionary in OTLP-compatible format.
        """
        return self._build_export_data(spans)

    def get_buffered(self) -> str:
        """Get buffered spans as JSON string."""
        data = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {
                                "key": "service.name",
                                "value": {"stringValue": self.service_name},
                            }
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "otelai", "version": "0.1.0"},
                            "spans": list(self._buffer),
                        }
                    ],
                }
            ]
        }
        return json.dumps(data, indent=2)

    def clear_buffer(self) -> None:
        """Clear the internal span buffer."""
        self._buffer.clear()

    def _build_export_data(self, spans: List[Span]) -> Dict[str, Any]:
        """Build the OTLP-compatible export structure."""
        # Group spans by trace_id
        traces: Dict[str, List[Dict[str, Any]]] = {}
        for span in spans:
            traces.setdefault(span.trace_id, []).append(span.to_dict())

        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {
                                "key": "service.name",
                                "value": {"stringValue": self.service_name},
                            }
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "otelai", "version": "0.1.0"},
                            "spans": all_spans,
                        }
                        for all_spans in traces.values()
                    ],
                }
            ]
        }
