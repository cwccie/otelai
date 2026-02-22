"""Tests for trace exporters — JSON, Console, and File."""

from __future__ import annotations

import io
import json
import os
from typing import List

from otelai.exporters import ConsoleExporter, FileExporter, JsonExporter
from otelai.spans import Span, SpanKind, SpanStatus
from otelai.tracer import AITracer


class TestJsonExporter:
    """Tests for JSON export."""

    def test_export_empty(self):
        exporter = JsonExporter()
        result = exporter.export([])
        data = json.loads(result)
        assert "resourceSpans" in data

    def test_export_single_span(self, sample_llm_span: Span):
        exporter = JsonExporter(service_name="test-svc")
        result = exporter.export([sample_llm_span])
        data = json.loads(result)

        assert len(data["resourceSpans"]) == 1
        resource = data["resourceSpans"][0]

        # Check service name
        svc_attr = resource["resource"]["attributes"][0]
        assert svc_attr["key"] == "service.name"
        assert svc_attr["value"]["stringValue"] == "test-svc"

        # Check span data
        spans = resource["scopeSpans"][0]["spans"]
        assert len(spans) == 1
        assert spans[0]["name"] == "chat_completion"
        assert spans[0]["kind"] == "llm_call"

    def test_export_multiple_spans(self, sample_spans: List[Span]):
        exporter = JsonExporter()
        result = exporter.export(sample_spans)
        data = json.loads(result)

        # Both spans share the same trace_id, so one scopeSpans entry
        scope_spans = data["resourceSpans"][0]["scopeSpans"]
        assert len(scope_spans) == 1
        spans = scope_spans[0]["spans"]
        assert len(spans) == 2

    def test_export_to_dict(self, sample_llm_span: Span):
        exporter = JsonExporter()
        data = exporter.export_to_dict([sample_llm_span])
        assert isinstance(data, dict)
        assert "resourceSpans" in data

    def test_export_span_buffer(self, sample_llm_span: Span):
        exporter = JsonExporter()
        exporter.export_span(sample_llm_span)
        result = exporter.get_buffered()
        data = json.loads(result)
        spans = data["resourceSpans"][0]["scopeSpans"][0]["spans"]
        assert len(spans) == 1

    def test_clear_buffer(self, sample_llm_span: Span):
        exporter = JsonExporter()
        exporter.export_span(sample_llm_span)
        exporter.clear_buffer()
        result = exporter.get_buffered()
        data = json.loads(result)
        spans = data["resourceSpans"][0]["scopeSpans"][0]["spans"]
        assert len(spans) == 0

    def test_export_preserves_attributes(self, sample_llm_span: Span):
        exporter = JsonExporter()
        result = exporter.export([sample_llm_span])
        data = json.loads(result)
        span_data = data["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        attrs = {a["key"]: a["value"] for a in span_data["attributes"]}
        assert attrs["ai.model.name"]["stringValue"] == "gpt-4"
        assert attrs["ai.prompt.tokens"]["intValue"] == 150

    def test_export_preserves_parent_id(self, sample_rag_span: Span):
        exporter = JsonExporter()
        result = exporter.export([sample_rag_span])
        data = json.loads(result)
        span_data = data["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        assert span_data["parentSpanId"] == "bbb222"


class TestConsoleExporter:
    """Tests for console export."""

    def test_export_span_to_output(self, sample_llm_span: Span):
        buf = io.StringIO()
        exporter = ConsoleExporter(output=buf)
        exporter.export_span(sample_llm_span)
        output = buf.getvalue()
        assert "chat_completion" in output
        assert "[OK]" in output

    def test_export_multiple_spans(self, sample_spans: List[Span]):
        buf = io.StringIO()
        exporter = ConsoleExporter(output=buf)
        result = exporter.export(sample_spans)
        assert "chat_completion" in result
        assert "vector_search" in result
        assert "2 spans" in result

    def test_export_with_model_info(self, sample_llm_span: Span):
        buf = io.StringIO()
        exporter = ConsoleExporter(output=buf)
        exporter.export_span(sample_llm_span)
        output = buf.getvalue()
        assert "gpt-4" in output

    def test_export_verbose(self, sample_llm_span: Span):
        buf = io.StringIO()
        exporter = ConsoleExporter(output=buf, verbose=True)
        exporter.export_span(sample_llm_span)
        output = buf.getvalue()
        assert "ai.model.provider" in output

    def test_error_span_display(self):
        span = Span(
            name="failed_op",
            kind=SpanKind.LLM_CALL,
            start_time=100.0,
            end_time=100.5,
            status=SpanStatus.error("timeout"),
        )
        buf = io.StringIO()
        exporter = ConsoleExporter(output=buf)
        exporter.export_span(span)
        output = buf.getvalue()
        assert "[ERR]" in output

    def test_active_span_display(self):
        span = Span(name="running", kind=SpanKind.INTERNAL)
        buf = io.StringIO()
        exporter = ConsoleExporter(output=buf)
        exporter.export_span(span)
        output = buf.getvalue()
        assert "active" in output


class TestFileExporter:
    """Tests for JSONL file export."""

    def test_export_span_creates_file(self, tmp_trace_file: str, sample_llm_span: Span):
        exporter = FileExporter(tmp_trace_file)
        exporter.export_span(sample_llm_span)
        assert os.path.exists(tmp_trace_file)

    def test_export_span_writes_jsonl(self, tmp_trace_file: str, sample_llm_span: Span):
        exporter = FileExporter(tmp_trace_file)
        exporter.export_span(sample_llm_span)

        with open(tmp_trace_file, "r") as f:
            lines = f.readlines()
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["name"] == "chat_completion"

    def test_export_appends(self, tmp_trace_file: str, sample_spans: List[Span]):
        exporter = FileExporter(tmp_trace_file)
        for span in sample_spans:
            exporter.export_span(span)

        with open(tmp_trace_file, "r") as f:
            lines = f.readlines()
        assert len(lines) == 2

    def test_export_multiple(self, tmp_trace_file: str, sample_spans: List[Span]):
        exporter = FileExporter(tmp_trace_file)
        result = exporter.export(sample_spans)
        assert result == tmp_trace_file

        with open(tmp_trace_file, "r") as f:
            lines = f.readlines()
        assert len(lines) == 2

    def test_read_spans(self, tmp_trace_file: str, sample_spans: List[Span]):
        exporter = FileExporter(tmp_trace_file)
        exporter.export(sample_spans)

        spans = exporter.read_spans()
        assert len(spans) == 2
        assert spans[0]["name"] == "chat_completion"
        assert spans[1]["name"] == "vector_search"

    def test_read_empty_file(self, tmp_trace_file: str):
        exporter = FileExporter(tmp_trace_file)
        spans = exporter.read_spans()
        assert spans == []

    def test_span_count(self, tmp_trace_file: str, sample_spans: List[Span]):
        exporter = FileExporter(tmp_trace_file)
        assert exporter.span_count == 0
        exporter.export(sample_spans)
        assert exporter.span_count == 2

    def test_includes_resource(self, tmp_trace_file: str, sample_llm_span: Span):
        exporter = FileExporter(tmp_trace_file, service_name="my-svc")
        exporter.export_span(sample_llm_span)

        spans = exporter.read_spans()
        assert spans[0]["resource"]["service.name"] == "my-svc"

    def test_no_resource(self, tmp_trace_file: str, sample_llm_span: Span):
        exporter = FileExporter(tmp_trace_file, include_resource=False)
        exporter.export_span(sample_llm_span)

        spans = exporter.read_spans()
        assert "resource" not in spans[0]

    def test_creates_parent_directory(self, tmp_path):
        filepath = str(tmp_path / "subdir" / "traces.jsonl")
        exporter = FileExporter(filepath)
        span = Span(name="test", start_time=1.0, end_time=2.0)
        exporter.export_span(span)
        assert os.path.exists(filepath)


class TestExporterIntegration:
    """Test exporters integrated with AITracer."""

    def test_tracer_auto_exports_to_json(self, tracer: AITracer):
        exporter = JsonExporter()
        tracer.add_exporter(exporter)

        with tracer.span("auto_export_test"):
            pass

        buffered = exporter.get_buffered()
        data = json.loads(buffered)
        spans = data["resourceSpans"][0]["scopeSpans"][0]["spans"]
        assert len(spans) == 1
        assert spans[0]["name"] == "auto_export_test"

    def test_tracer_auto_exports_to_file(self, tracer: AITracer, tmp_trace_file: str):
        exporter = FileExporter(tmp_trace_file)
        tracer.add_exporter(exporter)

        with tracer.span("file_test"):
            pass

        spans = exporter.read_spans()
        assert len(spans) == 1

    def test_multiple_exporters(self, tracer: AITracer, tmp_trace_file: str):
        json_exp = JsonExporter()
        file_exp = FileExporter(tmp_trace_file)
        console_buf = io.StringIO()
        console_exp = ConsoleExporter(output=console_buf)

        tracer.add_exporter(json_exp)
        tracer.add_exporter(file_exp)
        tracer.add_exporter(console_exp)

        with tracer.span("multi_export"):
            pass

        # All three should have received the span
        assert "multi_export" in json_exp.get_buffered()
        assert file_exp.span_count == 1
        assert "multi_export" in console_buf.getvalue()
