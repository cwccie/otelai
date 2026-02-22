"""File exporter for AI traces.

Appends trace spans to a JSONL (JSON Lines) file for persistent
storage and later analysis.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List

from otelai.spans import Span

logger = logging.getLogger(__name__)


class FileExporter:
    """Append spans to a JSONL file.

    Each span is written as a single JSON line for efficient
    streaming reads and appends.

    Example::

        exporter = FileExporter("traces.jsonl")
        tracer.add_exporter(exporter)
        # Spans are appended to file as they complete
    """

    def __init__(
        self,
        filepath: str,
        flush_every: int = 1,
        include_resource: bool = True,
        service_name: str = "otelai",
    ) -> None:
        self.filepath = filepath
        self.flush_every = flush_every
        self.include_resource = include_resource
        self.service_name = service_name
        self._write_count = 0
        self._lock = threading.Lock()

        # Ensure parent directory exists
        parent = Path(filepath).parent
        if not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
            logger.info("Created directory: %s", parent)

    def export_span(self, span: Span) -> None:
        """Append a single span to the JSONL file."""
        record = self._build_record(span)
        with self._lock:
            with open(self.filepath, "a") as f:
                f.write(json.dumps(record) + "\n")
                self._write_count += 1
                if self._write_count % self.flush_every == 0:
                    f.flush()

    def export(self, spans: List[Span]) -> str:
        """Append multiple spans to the JSONL file.

        Args:
            spans: List of completed spans.

        Returns:
            The filepath where spans were written.
        """
        with self._lock:
            with open(self.filepath, "a") as f:
                for span in spans:
                    record = self._build_record(span)
                    f.write(json.dumps(record) + "\n")
                    self._write_count += 1
                f.flush()

        logger.info("Exported %d spans to %s", len(spans), self.filepath)
        return self.filepath

    def read_spans(self) -> List[Dict[str, Any]]:
        """Read all spans from the JSONL file.

        Returns:
            List of span dictionaries.
        """
        spans: List[Dict[str, Any]] = []
        if not os.path.exists(self.filepath):
            return spans

        with open(self.filepath, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        spans.append(json.loads(line))
                    except json.JSONDecodeError:
                        logger.warning("Skipping malformed line in %s", self.filepath)
        return spans

    @property
    def span_count(self) -> int:
        """Count the number of spans in the file."""
        if not os.path.exists(self.filepath):
            return 0
        count = 0
        with open(self.filepath, "r") as f:
            for line in f:
                if line.strip():
                    count += 1
        return count

    def _build_record(self, span: Span) -> Dict[str, Any]:
        """Build a JSONL record from a span."""
        record = span.to_dict()
        if self.include_resource:
            record["resource"] = {
                "service.name": self.service_name,
            }
        return record
