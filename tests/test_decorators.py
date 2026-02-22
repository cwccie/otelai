"""Tests for decorator-based instrumentation."""

from __future__ import annotations

import time

import pytest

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
    AI_TOOL_DURATION_MS,
    AI_TOOL_INPUT,
    AI_TOOL_NAME,
    AI_TOOL_OUTPUT,
    AI_TOTAL_TOKENS,
    STATUS_ERROR,
    STATUS_OK,
)
from otelai.decorators import trace_agent, trace_llm, trace_retrieval, trace_tool
from otelai.spans import SpanKind
from otelai.tracer import AITracer


class TestTraceLLM:
    """Tests for @trace_llm decorator."""

    def test_basic_llm_trace(self, tracer: AITracer):
        @trace_llm(model="gpt-4", provider="openai", tracer=tracer)
        def call_llm(prompt: str) -> dict:
            return {"text": "hello"}

        result = call_llm("test prompt")
        assert result == {"text": "hello"}

        spans = tracer.get_completed_spans()
        assert len(spans) == 1
        span = spans[0]
        assert span.kind == SpanKind.LLM_CALL
        assert span.attributes[AI_MODEL_NAME] == "gpt-4"
        assert span.attributes[AI_MODEL_PROVIDER] == "openai"
        assert span.status.code == STATUS_OK

    def test_llm_trace_extracts_tokens_from_dict(self, tracer: AITracer):
        @trace_llm(model="gpt-4", tracer=tracer)
        def call_llm(prompt: str) -> dict:
            return {
                "text": "response",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                },
            }

        call_llm("prompt")
        span = tracer.get_completed_spans()[0]
        assert span.attributes[AI_PROMPT_TOKENS] == 100
        assert span.attributes[AI_COMPLETION_TOKENS] == 50
        assert span.attributes[AI_TOTAL_TOKENS] == 150

    def test_llm_trace_extracts_tokens_flat_dict(self, tracer: AITracer):
        @trace_llm(model="claude", tracer=tracer)
        def call_llm(prompt: str) -> dict:
            return {
                "text": "hi",
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
            }

        call_llm("prompt")
        span = tracer.get_completed_spans()[0]
        assert span.attributes[AI_PROMPT_TOKENS] == 20

    def test_llm_trace_captures_output(self, tracer: AITracer):
        @trace_llm(model="gpt-4", tracer=tracer, capture_output=True)
        def call_llm(prompt: str) -> str:
            return "Hello world"

        call_llm("say hi")
        span = tracer.get_completed_spans()[0]
        assert "Hello world" in span.attributes.get("ai.output", "")

    def test_llm_trace_records_exception(self, tracer: AITracer):
        @trace_llm(model="gpt-4", tracer=tracer)
        def call_llm(prompt: str) -> dict:
            raise ConnectionError("API down")

        with pytest.raises(ConnectionError):
            call_llm("test")

        span = tracer.get_completed_spans()[0]
        assert span.status.code == STATUS_ERROR
        assert "API down" in span.status.message

    def test_llm_trace_preserves_function_name(self, tracer: AITracer):
        @trace_llm(model="gpt-4", tracer=tracer)
        def my_llm_function(prompt: str) -> dict:
            """My docstring."""
            return {}

        assert my_llm_function.__name__ == "my_llm_function"
        assert my_llm_function.__doc__ == "My docstring."

    def test_llm_trace_timing(self, tracer: AITracer):
        @trace_llm(model="gpt-4", tracer=tracer)
        def slow_llm(prompt: str) -> dict:
            time.sleep(0.05)
            return {}

        slow_llm("test")
        span = tracer.get_completed_spans()[0]
        assert span.duration_ms is not None
        assert span.duration_ms >= 40


class TestTraceRetrieval:
    """Tests for @trace_retrieval decorator."""

    def test_basic_retrieval_trace(self, tracer: AITracer):
        @trace_retrieval(source="qdrant", tracer=tracer)
        def search(query: str) -> list:
            return [{"text": "doc1"}, {"text": "doc2"}]

        results = search("test query")
        assert len(results) == 2

        span = tracer.get_completed_spans()[0]
        assert span.kind == SpanKind.RAG_RETRIEVAL
        assert span.attributes[AI_RAG_SOURCE] == "qdrant"
        assert span.attributes[AI_RAG_QUERY] == "test query"
        assert span.attributes[AI_RAG_NUM_RESULTS] == 2

    def test_retrieval_captures_kwarg_query(self, tracer: AITracer):
        @trace_retrieval(source="pinecone", tracer=tracer)
        def search(*, query: str) -> list:
            return []

        search(query="kwarg query")
        span = tracer.get_completed_spans()[0]
        assert span.attributes[AI_RAG_QUERY] == "kwarg query"

    def test_retrieval_tuple_results(self, tracer: AITracer):
        @trace_retrieval(source="chroma", tracer=tracer)
        def search(query: str) -> tuple:
            return ("a", "b", "c")

        search("test")
        span = tracer.get_completed_spans()[0]
        assert span.attributes[AI_RAG_NUM_RESULTS] == 3

    def test_retrieval_non_list_result(self, tracer: AITracer):
        @trace_retrieval(source="custom", tracer=tracer)
        def search(query: str) -> str:
            return "single result"

        search("test")
        span = tracer.get_completed_spans()[0]
        assert AI_RAG_NUM_RESULTS not in span.attributes

    def test_retrieval_exception(self, tracer: AITracer):
        @trace_retrieval(source="qdrant", tracer=tracer)
        def search(query: str) -> list:
            raise TimeoutError("connection timeout")

        with pytest.raises(TimeoutError):
            search("test")

        span = tracer.get_completed_spans()[0]
        assert span.status.code == STATUS_ERROR


class TestTraceAgent:
    """Tests for @trace_agent decorator."""

    def test_basic_agent_trace(self, tracer: AITracer):
        @trace_agent(agent_name="router", tracer=tracer)
        def decide(state: dict) -> str:
            return "route_to_search"

        result = decide({"input": "find docs"})
        assert result == "route_to_search"

        span = tracer.get_completed_spans()[0]
        assert span.kind == SpanKind.AGENT_DECISION
        assert span.attributes[AI_AGENT_NAME] == "router"
        assert span.attributes[AI_AGENT_ACTION] == "route_to_search"

    def test_agent_non_string_result(self, tracer: AITracer):
        @trace_agent(agent_name="planner", tracer=tracer)
        def plan(state: dict) -> dict:
            return {"steps": ["a", "b"]}

        plan({})
        span = tracer.get_completed_spans()[0]
        assert AI_AGENT_ACTION not in span.attributes

    def test_agent_exception(self, tracer: AITracer):
        @trace_agent(agent_name="critic", tracer=tracer)
        def critique(state: dict) -> str:
            raise ValueError("invalid state")

        with pytest.raises(ValueError):
            critique({})

        span = tracer.get_completed_spans()[0]
        assert span.status.code == STATUS_ERROR


class TestTraceTool:
    """Tests for @trace_tool decorator."""

    def test_basic_tool_trace(self, tracer: AITracer):
        @trace_tool(tool_name="web_search", tracer=tracer)
        def search(query: str) -> list:
            return ["result1", "result2"]

        results = search("otelai")
        assert results == ["result1", "result2"]

        span = tracer.get_completed_spans()[0]
        assert span.kind == SpanKind.TOOL_CALL
        assert span.attributes[AI_TOOL_NAME] == "web_search"
        assert AI_TOOL_DURATION_MS in span.attributes

    def test_tool_captures_input(self, tracer: AITracer):
        @trace_tool(tool_name="calc", capture_input=True, tracer=tracer)
        def calculate(x: int, y: int) -> int:
            return x + y

        calculate(3, 4)
        span = tracer.get_completed_spans()[0]
        assert "3" in span.attributes[AI_TOOL_INPUT]
        assert "4" in span.attributes[AI_TOOL_INPUT]

    def test_tool_captures_output(self, tracer: AITracer):
        @trace_tool(tool_name="fetch", capture_output=True, tracer=tracer)
        def fetch(url: str) -> str:
            return "page content"

        fetch("https://example.com")
        span = tracer.get_completed_spans()[0]
        assert span.attributes[AI_TOOL_OUTPUT] == "page content"

    def test_tool_duration_tracked(self, tracer: AITracer):
        @trace_tool(tool_name="slow_tool", tracer=tracer)
        def slow_op() -> str:
            time.sleep(0.05)
            return "done"

        slow_op()
        span = tracer.get_completed_spans()[0]
        assert span.attributes[AI_TOOL_DURATION_MS] >= 40

    def test_tool_exception(self, tracer: AITracer):
        @trace_tool(tool_name="broken", tracer=tracer)
        def broken_tool() -> None:
            raise RuntimeError("tool broke")

        with pytest.raises(RuntimeError):
            broken_tool()

        span = tracer.get_completed_spans()[0]
        assert span.status.code == STATUS_ERROR


class TestDecoratorComposition:
    """Tests for combining decorators with tracer context."""

    def test_nested_decorated_calls(self, tracer: AITracer):
        @trace_retrieval(source="qdrant", tracer=tracer)
        def retrieve(query: str) -> list:
            return [{"text": "doc"}]

        @trace_llm(model="gpt-4", tracer=tracer)
        def generate(docs: list, query: str) -> dict:
            return {"text": "answer", "usage": {"total_tokens": 50}}

        with tracer.span("rag_pipeline", kind=SpanKind.CHAIN) as pipeline:
            docs = retrieve("question")
            generate(docs, "question")

        spans = tracer.get_completed_spans()
        assert len(spans) == 3  # retrieve + generate + pipeline

        # Check that retrieve and generate have pipeline as parent
        pipeline_id = pipeline.span_id
        child_spans = [s for s in spans if s.parent_id == pipeline_id]
        assert len(child_spans) == 2
