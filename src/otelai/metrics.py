"""Aggregate metrics for AI/ML operations.

Tracks cumulative statistics across traced operations including
total calls, token usage, latency distributions, error rates,
and cost estimation.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from otelai.attributes import (
    AI_COMPLETION_TOKENS,
    AI_COST_TOTAL,
    AI_MODEL_NAME,
    AI_PROMPT_TOKENS,
    AI_TOTAL_TOKENS,
    STATUS_ERROR,
)
from otelai.spans import Span, SpanKind

logger = logging.getLogger(__name__)


# Default cost per 1K tokens (USD) for common models
DEFAULT_COST_TABLE: Dict[str, Dict[str, float]] = {
    "gpt-4": {"prompt": 0.03, "completion": 0.06},
    "gpt-4-turbo": {"prompt": 0.01, "completion": 0.03},
    "gpt-3.5-turbo": {"prompt": 0.0005, "completion": 0.0015},
    "claude-3-opus": {"prompt": 0.015, "completion": 0.075},
    "claude-3-sonnet": {"prompt": 0.003, "completion": 0.015},
    "claude-3-haiku": {"prompt": 0.00025, "completion": 0.00125},
    "gemini-pro": {"prompt": 0.00025, "completion": 0.0005},
    "gemini-flash": {"prompt": 0.000075, "completion": 0.0003},
}


@dataclass
class MetricsSummary:
    """Summary of aggregate metrics."""

    total_spans: int = 0
    total_llm_calls: int = 0
    total_rag_retrievals: int = 0
    total_agent_decisions: int = 0
    total_tool_calls: int = 0
    total_embeddings: int = 0
    total_chains: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_errors: int = 0
    total_cost_usd: float = 0.0
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    min_latency_ms: float = 0.0
    error_rate: float = 0.0
    calls_by_model: Dict[str, int] = field(default_factory=dict)
    tokens_by_model: Dict[str, int] = field(default_factory=dict)
    cost_by_model: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "total_spans": self.total_spans,
            "total_llm_calls": self.total_llm_calls,
            "total_rag_retrievals": self.total_rag_retrievals,
            "total_agent_decisions": self.total_agent_decisions,
            "total_tool_calls": self.total_tool_calls,
            "total_embeddings": self.total_embeddings,
            "total_chains": self.total_chains,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_errors": self.total_errors,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "p99_latency_ms": round(self.p99_latency_ms, 2),
            "max_latency_ms": round(self.max_latency_ms, 2),
            "min_latency_ms": round(self.min_latency_ms, 2),
            "error_rate": round(self.error_rate, 4),
            "calls_by_model": self.calls_by_model,
            "tokens_by_model": self.tokens_by_model,
            "cost_by_model": {k: round(v, 6) for k, v in self.cost_by_model.items()},
        }


class AIMetrics:
    """Aggregate metrics tracker for AI/ML operations.

    Processes completed spans to compute statistics about LLM usage,
    token consumption, latency, error rates, and cost.

    Example::

        metrics = AIMetrics()
        metrics.record_spans(tracer.get_completed_spans())
        summary = metrics.summarize()
        print(f"Total cost: ${summary.total_cost_usd:.4f}")
    """

    def __init__(
        self,
        cost_table: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        self._spans: List[Span] = []
        self._lock = threading.Lock()
        self._cost_table = cost_table or DEFAULT_COST_TABLE

    def record_span(self, span: Span) -> None:
        """Record a single completed span."""
        with self._lock:
            self._spans.append(span)

    def record_spans(self, spans: List[Span]) -> None:
        """Record multiple completed spans."""
        with self._lock:
            self._spans.extend(spans)

    def clear(self) -> None:
        """Clear all recorded spans."""
        with self._lock:
            self._spans.clear()

    def _estimate_cost(self, span: Span) -> float:
        """Estimate cost for a span based on model and token counts."""
        model = span.attributes.get(AI_MODEL_NAME, "")

        # Check for explicit cost attribute
        if AI_COST_TOTAL in span.attributes:
            return float(span.attributes[AI_COST_TOTAL])

        # Look up cost table
        cost_entry = self._cost_table.get(model)
        if not cost_entry:
            return 0.0

        prompt_tokens = span.attributes.get(AI_PROMPT_TOKENS, 0)
        completion_tokens = span.attributes.get(AI_COMPLETION_TOKENS, 0)

        prompt_cost = (prompt_tokens / 1000) * cost_entry.get("prompt", 0)
        completion_cost = (completion_tokens / 1000) * cost_entry.get("completion", 0)
        return prompt_cost + completion_cost

    def summarize(self) -> MetricsSummary:
        """Compute aggregate metrics from all recorded spans.

        Returns:
            A MetricsSummary with computed statistics.
        """
        with self._lock:
            spans = list(self._spans)

        if not spans:
            return MetricsSummary()

        summary = MetricsSummary()
        summary.total_spans = len(spans)

        latencies: List[float] = []
        kind_counts = {kind: 0 for kind in SpanKind}

        for span in spans:
            # Count by kind
            kind_counts[span.kind] = kind_counts.get(span.kind, 0) + 1

            # Latency
            duration = span.duration_ms
            if duration is not None:
                latencies.append(duration)

            # Token counts
            prompt_t = span.attributes.get(AI_PROMPT_TOKENS, 0)
            comp_t = span.attributes.get(AI_COMPLETION_TOKENS, 0)
            total_t = span.attributes.get(AI_TOTAL_TOKENS, 0)

            if isinstance(prompt_t, (int, float)):
                summary.total_prompt_tokens += int(prompt_t)
            if isinstance(comp_t, (int, float)):
                summary.total_completion_tokens += int(comp_t)
            if isinstance(total_t, (int, float)):
                summary.total_tokens += int(total_t)

            # Errors
            if span.status.code == STATUS_ERROR:
                summary.total_errors += 1

            # Per-model tracking
            model = span.attributes.get(AI_MODEL_NAME)
            if model:
                summary.calls_by_model[model] = summary.calls_by_model.get(model, 0) + 1
                model_tokens = int(total_t) if isinstance(total_t, (int, float)) else 0
                summary.tokens_by_model[model] = (
                    summary.tokens_by_model.get(model, 0) + model_tokens
                )

            # Cost estimation
            cost = self._estimate_cost(span)
            summary.total_cost_usd += cost
            if model and cost > 0:
                summary.cost_by_model[model] = (
                    summary.cost_by_model.get(model, 0) + cost
                )

        # Kind counts
        summary.total_llm_calls = kind_counts.get(SpanKind.LLM_CALL, 0)
        summary.total_rag_retrievals = kind_counts.get(SpanKind.RAG_RETRIEVAL, 0)
        summary.total_agent_decisions = kind_counts.get(SpanKind.AGENT_DECISION, 0)
        summary.total_tool_calls = kind_counts.get(SpanKind.TOOL_CALL, 0)
        summary.total_embeddings = kind_counts.get(SpanKind.EMBEDDING, 0)
        summary.total_chains = kind_counts.get(SpanKind.CHAIN, 0)

        # Latency statistics
        if latencies:
            latencies.sort()
            summary.avg_latency_ms = sum(latencies) / len(latencies)
            summary.min_latency_ms = latencies[0]
            summary.max_latency_ms = latencies[-1]
            summary.p50_latency_ms = _percentile(latencies, 50)
            summary.p95_latency_ms = _percentile(latencies, 95)
            summary.p99_latency_ms = _percentile(latencies, 99)

        # Error rate
        if summary.total_spans > 0:
            summary.error_rate = summary.total_errors / summary.total_spans

        return summary


def _percentile(sorted_data: List[float], pct: float) -> float:
    """Compute percentile from sorted data."""
    if not sorted_data:
        return 0.0
    k = (len(sorted_data) - 1) * (pct / 100)
    f = int(k)
    c = f + 1
    if c >= len(sorted_data):
        return sorted_data[-1]
    d = k - f
    return sorted_data[f] + d * (sorted_data[c] - sorted_data[f])
