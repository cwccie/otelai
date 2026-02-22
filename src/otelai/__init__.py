"""otelai — OpenTelemetry-compatible instrumentation for AI/ML pipelines.

Trace LLM calls, RAG retrievals, agent decisions, and model inference
with semantic conventions for AI observability.

Example::

    from otelai import AITracer, trace_llm, SpanKind

    tracer = AITracer(service_name="my-ai-app")

    @trace_llm(model="gpt-4", provider="openai", tracer=tracer)
    def ask_gpt(prompt: str) -> dict:
        return call_llm(prompt)

    # Or use the context manager directly
    with tracer.span("rag_pipeline", kind=SpanKind.CHAIN) as span:
        docs = retrieve(query)
        answer = generate(docs, query)
        span.set_attribute("ai.total.tokens", answer.tokens)
"""

from otelai.attributes import (
    AI_AGENT_ACTION,
    AI_AGENT_NAME,
    AI_COMPLETION_TOKENS,
    AI_MODEL_NAME,
    AI_MODEL_PROVIDER,
    AI_PROMPT_TOKENS,
    AI_RAG_NUM_RESULTS,
    AI_RAG_QUERY,
    AI_RAG_SOURCE,
    AI_TOOL_NAME,
    AI_TOTAL_TOKENS,
)
from otelai.decorators import trace_agent, trace_llm, trace_retrieval, trace_tool
from otelai.exporters import ConsoleExporter, FileExporter, JsonExporter
from otelai.metrics import AIMetrics, MetricsSummary
from otelai.spans import Span, SpanEvent, SpanKind, SpanStatus
from otelai.tracer import AITracer, get_tracer, reset_default_tracer

__version__ = "0.1.0"

__all__ = [
    # Core
    "AITracer",
    "get_tracer",
    "reset_default_tracer",
    # Spans
    "Span",
    "SpanEvent",
    "SpanKind",
    "SpanStatus",
    # Decorators
    "trace_llm",
    "trace_retrieval",
    "trace_agent",
    "trace_tool",
    # Exporters
    "JsonExporter",
    "ConsoleExporter",
    "FileExporter",
    # Metrics
    "AIMetrics",
    "MetricsSummary",
    # Attributes
    "AI_MODEL_NAME",
    "AI_MODEL_PROVIDER",
    "AI_PROMPT_TOKENS",
    "AI_COMPLETION_TOKENS",
    "AI_TOTAL_TOKENS",
    "AI_RAG_SOURCE",
    "AI_RAG_NUM_RESULTS",
    "AI_RAG_QUERY",
    "AI_AGENT_NAME",
    "AI_AGENT_ACTION",
    "AI_TOOL_NAME",
]
