"""CLI smoke tests for otelai."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from otelai.attributes import AI_COMPLETION_TOKENS, AI_MODEL_NAME, AI_PROMPT_TOKENS, AI_TOTAL_TOKENS
from otelai.cli import cli
from otelai.exporters.file_exporter import FileExporter
from otelai.spans import Span, SpanKind, SpanStatus


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def trace_file(tmp_path):
    """Create a temporary trace file with sample spans."""
    filepath = str(tmp_path / "test.jsonl")
    exporter = FileExporter(filepath, service_name="test")

    spans = [
        Span(
            trace_id="trace-001",
            span_id="span-001",
            name="chat_completion",
            kind=SpanKind.LLM_CALL,
            start_time=1000.0,
            end_time=1000.5,
            attributes={
                AI_MODEL_NAME: "gpt-4",
                AI_PROMPT_TOKENS: 100,
                AI_COMPLETION_TOKENS: 50,
                AI_TOTAL_TOKENS: 150,
            },
            status=SpanStatus.ok(),
        ),
        Span(
            trace_id="trace-001",
            span_id="span-002",
            parent_id="span-001",
            name="vector_search",
            kind=SpanKind.RAG_RETRIEVAL,
            start_time=1000.1,
            end_time=1000.2,
            status=SpanStatus.ok(),
        ),
        Span(
            trace_id="trace-002",
            span_id="span-003",
            name="failed_call",
            kind=SpanKind.LLM_CALL,
            start_time=2000.0,
            end_time=2001.0,
            attributes={AI_MODEL_NAME: "claude"},
            status=SpanStatus.error("timeout"),
        ),
    ]

    exporter.export(spans)
    return filepath


class TestVersion:
    """Test version command."""

    def test_version(self, runner):
        result = runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output


class TestViewCommand:
    """Test the view command."""

    def test_view_basic(self, runner, trace_file):
        result = runner.invoke(cli, ["view", trace_file])
        assert result.exit_code == 0
        assert "chat_completion" in result.output
        assert "vector_search" in result.output
        assert "failed_call" in result.output

    def test_view_shows_trace_count(self, runner, trace_file):
        result = runner.invoke(cli, ["view", trace_file])
        assert "3 spans" in result.output
        assert "2 traces" in result.output

    def test_view_shows_status(self, runner, trace_file):
        result = runner.invoke(cli, ["view", trace_file])
        assert "[OK]" in result.output
        assert "[ERR]" in result.output

    def test_view_verbose(self, runner, trace_file):
        result = runner.invoke(cli, ["view", "--verbose", trace_file])
        assert result.exit_code == 0
        assert "ai.model.name" in result.output

    def test_view_filter_by_kind(self, runner, trace_file):
        result = runner.invoke(cli, ["view", "--kind", "llm_call", trace_file])
        assert result.exit_code == 0
        assert "chat_completion" in result.output
        assert "vector_search" not in result.output

    def test_view_nonexistent_file(self, runner):
        result = runner.invoke(cli, ["view", "/nonexistent/file.jsonl"])
        assert result.exit_code != 0

    def test_view_empty_filter(self, runner, trace_file):
        result = runner.invoke(cli, ["view", "--kind", "nonexistent_kind", trace_file])
        assert result.exit_code == 0
        assert "No spans found" in result.output


class TestStatsCommand:
    """Test the stats command."""

    def test_stats_basic(self, runner, trace_file):
        result = runner.invoke(cli, ["stats", trace_file])
        assert result.exit_code == 0
        assert "Total spans: 3" in result.output

    def test_stats_shows_errors(self, runner, trace_file):
        result = runner.invoke(cli, ["stats", trace_file])
        assert "Errors: 1" in result.output

    def test_stats_shows_kinds(self, runner, trace_file):
        result = runner.invoke(cli, ["stats", trace_file])
        assert "llm_call" in result.output
        assert "rag_retrieval" in result.output

    def test_stats_shows_models(self, runner, trace_file):
        result = runner.invoke(cli, ["stats", trace_file])
        assert "gpt-4" in result.output

    def test_stats_shows_tokens(self, runner, trace_file):
        result = runner.invoke(cli, ["stats", trace_file])
        assert "150" in result.output  # total tokens

    def test_stats_json_output(self, runner, trace_file):
        result = runner.invoke(cli, ["stats", "--json-output", trace_file])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["total_spans"] == 3
        assert data["errors"] == 1
        assert "llm_call" in data["spans_by_kind"]

    def test_stats_nonexistent_file(self, runner):
        result = runner.invoke(cli, ["stats", "/nonexistent/file.jsonl"])
        assert result.exit_code != 0

    def test_stats_latency(self, runner, trace_file):
        result = runner.invoke(cli, ["stats", trace_file])
        assert "Latency:" in result.output
