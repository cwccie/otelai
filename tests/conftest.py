"""Shared fixtures for otelai tests."""

from __future__ import annotations

import time
from typing import Any, Dict, List

import pytest

from otelai.attributes import (
    AI_COMPLETION_TOKENS,
    AI_MODEL_NAME,
    AI_MODEL_PROVIDER,
    AI_PROMPT_TOKENS,
    AI_RAG_NUM_RESULTS,
    AI_RAG_SOURCE,
    AI_TOTAL_TOKENS,
)
from otelai.spans import Span, SpanKind, SpanStatus
from otelai.tracer import AITracer, reset_default_tracer


@pytest.fixture
def tracer() -> AITracer:
    """Create a fresh AITracer for testing."""
    return AITracer(service_name="test-service")


@pytest.fixture(autouse=True)
def reset_global_tracer() -> None:
    """Reset the global default tracer before each test."""
    reset_default_tracer()


@pytest.fixture
def sample_llm_span() -> Span:
    """Create a sample completed LLM call span."""
    span = Span(
        trace_id="aaa111",
        span_id="bbb222",
        name="chat_completion",
        kind=SpanKind.LLM_CALL,
        start_time=1000.0,
        end_time=1000.5,
        attributes={
            AI_MODEL_NAME: "gpt-4",
            AI_MODEL_PROVIDER: "openai",
            AI_PROMPT_TOKENS: 150,
            AI_COMPLETION_TOKENS: 80,
            AI_TOTAL_TOKENS: 230,
        },
        status=SpanStatus.ok(),
    )
    return span


@pytest.fixture
def sample_rag_span() -> Span:
    """Create a sample completed RAG retrieval span."""
    span = Span(
        trace_id="aaa111",
        span_id="ccc333",
        parent_id="bbb222",
        name="vector_search",
        kind=SpanKind.RAG_RETRIEVAL,
        start_time=1000.1,
        end_time=1000.2,
        attributes={
            AI_RAG_SOURCE: "qdrant",
            AI_RAG_NUM_RESULTS: 5,
        },
        status=SpanStatus.ok(),
    )
    return span


@pytest.fixture
def sample_spans(sample_llm_span: Span, sample_rag_span: Span) -> List[Span]:
    """A list of sample spans from the same trace."""
    return [sample_llm_span, sample_rag_span]


@pytest.fixture
def mock_llm_function():
    """A mock function that simulates an LLM call."""
    def llm_call(prompt: str) -> Dict[str, Any]:
        time.sleep(0.01)
        return {
            "text": "Hello, world!",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
    return llm_call


@pytest.fixture
def mock_retrieval_function():
    """A mock function that simulates RAG retrieval."""
    def retrieve(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        time.sleep(0.01)
        return [
            {"text": f"Result {i}", "score": 0.9 - i * 0.1}
            for i in range(top_k)
        ]
    return retrieve


@pytest.fixture
def mock_agent_function():
    """A mock function that simulates an agent decision."""
    def decide(state: Dict[str, Any]) -> str:
        time.sleep(0.01)
        return "route_to_search"
    return decide


@pytest.fixture
def mock_tool_function():
    """A mock function that simulates a tool call."""
    def tool_exec(query: str) -> List[str]:
        time.sleep(0.01)
        return ["result1", "result2"]
    return tool_exec


@pytest.fixture
def tmp_trace_file(tmp_path):
    """Provide a temporary file path for trace output."""
    return str(tmp_path / "test_traces.jsonl")
