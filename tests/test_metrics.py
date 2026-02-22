"""Tests for aggregate AI metrics computation."""

from __future__ import annotations

from otelai.attributes import (
    AI_COMPLETION_TOKENS,
    AI_COST_TOTAL,
    AI_MODEL_NAME,
    AI_PROMPT_TOKENS,
    AI_TOTAL_TOKENS,
    STATUS_ERROR,
    STATUS_OK,
)
from otelai.metrics import AIMetrics, MetricsSummary, _percentile
from otelai.spans import Span, SpanKind, SpanStatus


def _make_span(
    name: str = "test",
    kind: SpanKind = SpanKind.LLM_CALL,
    start: float = 1000.0,
    end: float = 1000.5,
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    status: str = STATUS_OK,
    cost: float = 0.0,
) -> Span:
    attrs = {}
    if model:
        attrs[AI_MODEL_NAME] = model
    if prompt_tokens:
        attrs[AI_PROMPT_TOKENS] = prompt_tokens
    if completion_tokens:
        attrs[AI_COMPLETION_TOKENS] = completion_tokens
    if total_tokens:
        attrs[AI_TOTAL_TOKENS] = total_tokens
    if cost:
        attrs[AI_COST_TOTAL] = cost

    return Span(
        name=name,
        kind=kind,
        start_time=start,
        end_time=end,
        attributes=attrs,
        status=SpanStatus(code=status),
    )


class TestAIMetricsEmpty:
    """Tests for empty metrics."""

    def test_empty_summary(self):
        metrics = AIMetrics()
        summary = metrics.summarize()
        assert summary.total_spans == 0
        assert summary.total_llm_calls == 0
        assert summary.avg_latency_ms == 0.0
        assert summary.error_rate == 0.0

    def test_clear(self):
        metrics = AIMetrics()
        metrics.record_span(_make_span())
        metrics.clear()
        assert metrics.summarize().total_spans == 0


class TestAIMetricsCounting:
    """Tests for span counting by kind."""

    def test_count_llm_calls(self):
        metrics = AIMetrics()
        metrics.record_spans([
            _make_span(kind=SpanKind.LLM_CALL),
            _make_span(kind=SpanKind.LLM_CALL),
        ])
        summary = metrics.summarize()
        assert summary.total_spans == 2
        assert summary.total_llm_calls == 2

    def test_count_rag_retrievals(self):
        metrics = AIMetrics()
        metrics.record_span(_make_span(kind=SpanKind.RAG_RETRIEVAL))
        assert metrics.summarize().total_rag_retrievals == 1

    def test_count_agent_decisions(self):
        metrics = AIMetrics()
        metrics.record_span(_make_span(kind=SpanKind.AGENT_DECISION))
        assert metrics.summarize().total_agent_decisions == 1

    def test_count_tool_calls(self):
        metrics = AIMetrics()
        metrics.record_span(_make_span(kind=SpanKind.TOOL_CALL))
        assert metrics.summarize().total_tool_calls == 1

    def test_count_embeddings(self):
        metrics = AIMetrics()
        metrics.record_span(_make_span(kind=SpanKind.EMBEDDING))
        assert metrics.summarize().total_embeddings == 1

    def test_count_chains(self):
        metrics = AIMetrics()
        metrics.record_span(_make_span(kind=SpanKind.CHAIN))
        assert metrics.summarize().total_chains == 1

    def test_mixed_kinds(self):
        metrics = AIMetrics()
        metrics.record_spans([
            _make_span(kind=SpanKind.LLM_CALL),
            _make_span(kind=SpanKind.RAG_RETRIEVAL),
            _make_span(kind=SpanKind.TOOL_CALL),
            _make_span(kind=SpanKind.AGENT_DECISION),
        ])
        summary = metrics.summarize()
        assert summary.total_spans == 4
        assert summary.total_llm_calls == 1
        assert summary.total_rag_retrievals == 1
        assert summary.total_tool_calls == 1
        assert summary.total_agent_decisions == 1


class TestAIMetricsTokens:
    """Tests for token counting."""

    def test_total_tokens(self):
        metrics = AIMetrics()
        metrics.record_spans([
            _make_span(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            _make_span(prompt_tokens=200, completion_tokens=100, total_tokens=300),
        ])
        summary = metrics.summarize()
        assert summary.total_prompt_tokens == 300
        assert summary.total_completion_tokens == 150
        assert summary.total_tokens == 450

    def test_tokens_by_model(self):
        metrics = AIMetrics()
        metrics.record_spans([
            _make_span(model="gpt-4", total_tokens=100),
            _make_span(model="gpt-4", total_tokens=200),
            _make_span(model="claude", total_tokens=50),
        ])
        summary = metrics.summarize()
        assert summary.tokens_by_model["gpt-4"] == 300
        assert summary.tokens_by_model["claude"] == 50


class TestAIMetricsLatency:
    """Tests for latency statistics."""

    def test_avg_latency(self):
        metrics = AIMetrics()
        metrics.record_spans([
            _make_span(start=1.0, end=1.1),   # 100ms
            _make_span(start=2.0, end=2.3),   # 300ms
        ])
        summary = metrics.summarize()
        assert abs(summary.avg_latency_ms - 200.0) < 1.0

    def test_min_max_latency(self):
        metrics = AIMetrics()
        metrics.record_spans([
            _make_span(start=1.0, end=1.1),   # 100ms
            _make_span(start=2.0, end=2.5),   # 500ms
            _make_span(start=3.0, end=3.2),   # 200ms
        ])
        summary = metrics.summarize()
        assert abs(summary.min_latency_ms - 100.0) < 1.0
        assert abs(summary.max_latency_ms - 500.0) < 1.0

    def test_percentiles(self):
        metrics = AIMetrics()
        # Create 100 spans with linearly increasing latency
        spans = [_make_span(start=0.0, end=i / 1000.0) for i in range(1, 101)]
        metrics.record_spans(spans)
        summary = metrics.summarize()
        # p50 should be around 50ms
        assert 45 < summary.p50_latency_ms < 55
        # p95 should be around 95ms
        assert 90 < summary.p95_latency_ms < 100


class TestAIMetricsErrors:
    """Tests for error rate computation."""

    def test_error_rate(self):
        metrics = AIMetrics()
        metrics.record_spans([
            _make_span(status=STATUS_OK),
            _make_span(status=STATUS_ERROR),
            _make_span(status=STATUS_OK),
            _make_span(status=STATUS_OK),
        ])
        summary = metrics.summarize()
        assert summary.total_errors == 1
        assert abs(summary.error_rate - 0.25) < 0.01

    def test_all_errors(self):
        metrics = AIMetrics()
        metrics.record_spans([
            _make_span(status=STATUS_ERROR),
            _make_span(status=STATUS_ERROR),
        ])
        summary = metrics.summarize()
        assert summary.error_rate == 1.0

    def test_no_errors(self):
        metrics = AIMetrics()
        metrics.record_spans([_make_span(status=STATUS_OK)])
        assert metrics.summarize().error_rate == 0.0


class TestAIMetricsCost:
    """Tests for cost estimation."""

    def test_explicit_cost(self):
        metrics = AIMetrics()
        metrics.record_span(_make_span(cost=0.05))
        summary = metrics.summarize()
        assert abs(summary.total_cost_usd - 0.05) < 0.001

    def test_cost_from_table(self):
        metrics = AIMetrics()
        # gpt-4: $0.03/1K prompt, $0.06/1K completion
        metrics.record_span(
            _make_span(model="gpt-4", prompt_tokens=1000, completion_tokens=500)
        )
        summary = metrics.summarize()
        expected = (1000 / 1000 * 0.03) + (500 / 1000 * 0.06)  # 0.03 + 0.03 = 0.06
        assert abs(summary.total_cost_usd - expected) < 0.001

    def test_cost_by_model(self):
        metrics = AIMetrics()
        metrics.record_spans([
            _make_span(model="gpt-4", prompt_tokens=1000, completion_tokens=500),
            _make_span(model="gpt-3.5-turbo", prompt_tokens=2000, completion_tokens=1000),
        ])
        summary = metrics.summarize()
        assert "gpt-4" in summary.cost_by_model
        assert "gpt-3.5-turbo" in summary.cost_by_model

    def test_unknown_model_zero_cost(self):
        metrics = AIMetrics()
        metrics.record_span(
            _make_span(model="custom-model", prompt_tokens=1000, completion_tokens=500)
        )
        summary = metrics.summarize()
        assert summary.total_cost_usd == 0.0

    def test_custom_cost_table(self):
        custom = {"my-model": {"prompt": 0.01, "completion": 0.02}}
        metrics = AIMetrics(cost_table=custom)
        metrics.record_span(
            _make_span(model="my-model", prompt_tokens=1000, completion_tokens=1000)
        )
        summary = metrics.summarize()
        expected = 0.01 + 0.02
        assert abs(summary.total_cost_usd - expected) < 0.001


class TestMetricsSummaryDict:
    """Tests for MetricsSummary serialization."""

    def test_to_dict(self):
        summary = MetricsSummary(total_spans=5, total_llm_calls=3, error_rate=0.1)
        d = summary.to_dict()
        assert d["total_spans"] == 5
        assert d["total_llm_calls"] == 3
        assert d["error_rate"] == 0.1

    def test_to_dict_rounds_floats(self):
        summary = MetricsSummary(
            avg_latency_ms=123.456789,
            total_cost_usd=0.123456789,
        )
        d = summary.to_dict()
        assert d["avg_latency_ms"] == 123.46
        assert d["total_cost_usd"] == 0.123457


class TestPercentile:
    """Tests for percentile helper."""

    def test_single_value(self):
        assert _percentile([5.0], 50) == 5.0

    def test_two_values(self):
        assert _percentile([1.0, 2.0], 50) == 1.5

    def test_empty(self):
        assert _percentile([], 50) == 0.0

    def test_p99_large_list(self):
        data = list(range(100))
        p99 = _percentile(data, 99)
        assert p99 > 95
