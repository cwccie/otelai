"""Tests for AITracer — span creation, nesting, and context management."""

from __future__ import annotations

import threading
import time

import pytest

from otelai.attributes import STATUS_ERROR, STATUS_OK
from otelai.spans import SpanKind
from otelai.tracer import AITracer, get_tracer, reset_default_tracer


class TestAITracerInit:
    """Tests for tracer initialization."""

    def test_init_default(self):
        tracer = AITracer()
        assert tracer.service_name == "otelai"
        assert tracer.get_completed_spans() == []
        assert tracer.get_active_spans() == []

    def test_init_custom_service_name(self):
        tracer = AITracer(service_name="my-service")
        assert tracer.service_name == "my-service"

    def test_init_with_trace_id(self):
        tracer = AITracer(default_trace_id="fixed-trace-id")
        span = tracer.start_span("test")
        assert span.trace_id == "fixed-trace-id"
        tracer.end_span(span)


class TestStartSpan:
    """Tests for starting spans."""

    def test_start_span_basic(self, tracer: AITracer):
        span = tracer.start_span("test_op")
        assert span.name == "test_op"
        assert span.kind == SpanKind.INTERNAL
        assert span.is_active
        assert span.trace_id
        assert span.span_id
        assert span.parent_id is None
        tracer.end_span(span)

    def test_start_span_with_kind(self, tracer: AITracer):
        span = tracer.start_span("llm", kind=SpanKind.LLM_CALL)
        assert span.kind == SpanKind.LLM_CALL
        tracer.end_span(span)

    def test_start_span_with_attributes(self, tracer: AITracer):
        attrs = {"ai.model.name": "gpt-4", "ai.model.provider": "openai"}
        span = tracer.start_span("llm", attributes=attrs)
        assert span.attributes["ai.model.name"] == "gpt-4"
        assert span.attributes["ai.model.provider"] == "openai"
        tracer.end_span(span)

    def test_start_span_explicit_trace_id(self, tracer: AITracer):
        span = tracer.start_span("test", trace_id="my-trace")
        assert span.trace_id == "my-trace"
        tracer.end_span(span)

    def test_start_span_explicit_parent_id(self, tracer: AITracer):
        span = tracer.start_span("test", parent_id="parent-123")
        assert span.parent_id == "parent-123"
        tracer.end_span(span)

    def test_start_span_recorded_as_active(self, tracer: AITracer):
        span = tracer.start_span("test")
        active = tracer.get_active_spans()
        assert len(active) == 1
        assert active[0].span_id == span.span_id
        tracer.end_span(span)


class TestEndSpan:
    """Tests for ending spans."""

    def test_end_span_basic(self, tracer: AITracer):
        span = tracer.start_span("test")
        tracer.end_span(span)
        assert not span.is_active
        assert span.end_time is not None
        assert span.duration_ms is not None

    def test_end_span_with_status(self, tracer: AITracer):
        span = tracer.start_span("test")
        tracer.end_span(span, status=STATUS_OK)
        assert span.status.code == STATUS_OK

    def test_end_span_with_output_attributes(self, tracer: AITracer):
        span = tracer.start_span("test")
        tracer.end_span(span, output_attributes={"result": "success"})
        assert span.attributes["result"] == "success"

    def test_end_span_moves_to_completed(self, tracer: AITracer):
        span = tracer.start_span("test")
        assert len(tracer.get_active_spans()) == 1
        assert len(tracer.get_completed_spans()) == 0

        tracer.end_span(span)
        assert len(tracer.get_active_spans()) == 0
        assert len(tracer.get_completed_spans()) == 1


class TestContextManager:
    """Tests for the span context manager."""

    def test_context_manager_basic(self, tracer: AITracer):
        with tracer.span("test_op") as span:
            assert span.is_active
            assert span.name == "test_op"

        assert not span.is_active
        assert span.status.code == STATUS_OK

    def test_context_manager_with_kind(self, tracer: AITracer):
        with tracer.span("embed", kind=SpanKind.EMBEDDING) as span:
            pass
        assert span.kind == SpanKind.EMBEDDING

    def test_context_manager_with_attributes(self, tracer: AITracer):
        with tracer.span("llm", attributes={"model": "gpt-4"}) as span:
            span.set_attribute("tokens", 100)

        assert span.attributes["model"] == "gpt-4"
        assert span.attributes["tokens"] == 100

    def test_context_manager_exception_sets_error(self, tracer: AITracer):
        with pytest.raises(ValueError, match="test error"):
            with tracer.span("failing_op") as span:
                raise ValueError("test error")

        assert span.status.code == STATUS_ERROR
        assert "test error" in span.status.message
        assert len(span.events) == 1
        assert span.events[0].name == "exception"

    def test_context_manager_records_span(self, tracer: AITracer):
        with tracer.span("op") as span:
            pass
        completed = tracer.get_completed_spans()
        assert len(completed) == 1
        assert completed[0].span_id == span.span_id

    def test_context_manager_duration(self, tracer: AITracer):
        with tracer.span("timed_op") as span:
            time.sleep(0.05)
        assert span.duration_ms is not None
        assert span.duration_ms >= 40  # allow some timing slack


class TestSpanNesting:
    """Tests for nested span relationships."""

    def test_nested_spans_parent_child(self, tracer: AITracer):
        with tracer.span("parent") as parent:
            with tracer.span("child") as child:
                pass

        assert child.parent_id == parent.span_id
        assert child.trace_id == parent.trace_id

    def test_deeply_nested_spans(self, tracer: AITracer):
        with tracer.span("root") as root:
            with tracer.span("middle") as middle:
                with tracer.span("leaf") as leaf:
                    pass

        assert middle.parent_id == root.span_id
        assert leaf.parent_id == middle.span_id
        assert root.trace_id == middle.trace_id == leaf.trace_id

    def test_sibling_spans(self, tracer: AITracer):
        with tracer.span("parent") as parent:
            with tracer.span("child_a") as a:
                pass
            with tracer.span("child_b") as b:
                pass

        assert a.parent_id == parent.span_id
        assert b.parent_id == parent.span_id
        assert a.span_id != b.span_id

    def test_nested_exception_doesnt_break_parent(self, tracer: AITracer):
        with tracer.span("parent") as parent:
            try:
                with tracer.span("child") as child:
                    raise RuntimeError("child failed")
            except RuntimeError:
                pass

        assert parent.status.code == STATUS_OK
        assert child.status.code == STATUS_ERROR


class TestGetTraces:
    """Tests for trace grouping."""

    def test_get_traces_groups_by_trace_id(self, tracer: AITracer):
        with tracer.span("op1") as s1:
            with tracer.span("op2"):
                pass

        traces = tracer.get_traces()
        assert len(traces) == 1
        trace_id = s1.trace_id
        assert len(traces[trace_id]) == 2

    def test_separate_traces(self, tracer: AITracer):
        with tracer.span("trace1_op"):
            pass
        with tracer.span("trace2_op"):
            pass

        traces = tracer.get_traces()
        # Each top-level span starts a new trace
        assert len(traces) == 2


class TestClearAndReset:
    """Tests for clearing spans and resetting tracer."""

    def test_clear(self, tracer: AITracer):
        with tracer.span("op"):
            pass
        assert len(tracer.get_completed_spans()) == 1
        tracer.clear()
        assert len(tracer.get_completed_spans()) == 0

    def test_get_default_tracer(self):
        t1 = get_tracer("svc")
        t2 = get_tracer()
        assert t1 is t2

    def test_reset_default_tracer(self):
        t1 = get_tracer("svc")
        reset_default_tracer()
        t2 = get_tracer("svc2")
        assert t1 is not t2


class TestThreadSafety:
    """Basic thread safety tests."""

    def test_concurrent_spans(self, tracer: AITracer):
        results = []

        def worker(name: str):
            with tracer.span(name) as span:
                time.sleep(0.01)
                results.append(span.span_id)

        threads = [threading.Thread(target=worker, args=(f"op_{i}",)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 10
        completed = tracer.get_completed_spans()
        assert len(completed) == 10
