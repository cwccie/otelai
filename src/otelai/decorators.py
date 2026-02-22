"""Decorator-based instrumentation for AI/ML functions.

Provides decorators that automatically trace LLM calls, RAG retrievals,
agent decisions, and tool calls with appropriate semantic attributes.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Any, Callable, Dict, Optional, TypeVar, cast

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
)
from otelai.spans import SpanKind
from otelai.tracer import AITracer, get_tracer

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def _extract_token_counts(result: Any) -> Dict[str, Any]:
    """Try to extract token counts from a result object."""
    attrs: Dict[str, Any] = {}
    if isinstance(result, dict):
        if "prompt_tokens" in result:
            attrs[AI_PROMPT_TOKENS] = result["prompt_tokens"]
        if "completion_tokens" in result:
            attrs[AI_COMPLETION_TOKENS] = result["completion_tokens"]
        if "total_tokens" in result:
            attrs[AI_TOTAL_TOKENS] = result["total_tokens"]
        # Also check usage sub-dict
        usage = result.get("usage", {})
        if isinstance(usage, dict):
            if "prompt_tokens" in usage:
                attrs[AI_PROMPT_TOKENS] = usage["prompt_tokens"]
            if "completion_tokens" in usage:
                attrs[AI_COMPLETION_TOKENS] = usage["completion_tokens"]
            if "total_tokens" in usage:
                attrs[AI_TOTAL_TOKENS] = usage["total_tokens"]
    elif hasattr(result, "usage"):
        usage = result.usage
        if hasattr(usage, "prompt_tokens"):
            attrs[AI_PROMPT_TOKENS] = usage.prompt_tokens
        if hasattr(usage, "completion_tokens"):
            attrs[AI_COMPLETION_TOKENS] = usage.completion_tokens
        if hasattr(usage, "total_tokens"):
            attrs[AI_TOTAL_TOKENS] = usage.total_tokens
    return attrs


def trace_llm(
    model: str = "unknown",
    provider: str = "unknown",
    tracer: Optional[AITracer] = None,
    capture_output: bool = False,
) -> Callable[[F], F]:
    """Decorator to trace LLM call functions.

    Automatically records model name, provider, timing, and token counts
    (if the return value contains usage information).

    Args:
        model: Name of the LLM model being called.
        provider: Provider of the LLM (e.g., "openai", "anthropic").
        tracer: Specific tracer instance (uses default if None).
        capture_output: Whether to capture the return value as an attribute.

    Example::

        @trace_llm(model="gpt-4", provider="openai")
        def ask_gpt(prompt: str) -> dict:
            return openai.chat.completions.create(...)
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t = tracer or get_tracer()
            attributes: Dict[str, Any] = {
                AI_MODEL_NAME: model,
                AI_MODEL_PROVIDER: provider,
            }

            with t.span(func.__name__, kind=SpanKind.LLM_CALL, attributes=attributes) as span:
                result = func(*args, **kwargs)

                # Extract token counts from result
                token_attrs = _extract_token_counts(result)
                if token_attrs:
                    span.set_attributes(token_attrs)

                if capture_output and result is not None:
                    span.set_attribute("ai.output", str(result)[:1000])

                return result

        return cast(F, wrapper)
    return decorator


def trace_retrieval(
    source: str = "unknown",
    tracer: Optional[AITracer] = None,
) -> Callable[[F], F]:
    """Decorator to trace RAG retrieval functions.

    Automatically records the retrieval source, timing, and result count.

    Args:
        source: Name of the retrieval source (e.g., "qdrant", "pinecone").
        tracer: Specific tracer instance (uses default if None).

    Example::

        @trace_retrieval(source="qdrant")
        def search_docs(query: str, top_k: int = 5) -> list:
            return qdrant.search(query, limit=top_k)
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t = tracer or get_tracer()
            attributes: Dict[str, Any] = {
                AI_RAG_SOURCE: source,
            }

            # Try to capture query from first positional arg or 'query' kwarg
            if args:
                attributes[AI_RAG_QUERY] = str(args[0])[:500]
            elif "query" in kwargs:
                attributes[AI_RAG_QUERY] = str(kwargs["query"])[:500]

            with t.span(func.__name__, kind=SpanKind.RAG_RETRIEVAL, attributes=attributes) as span:
                result = func(*args, **kwargs)

                # Record number of results if iterable
                if isinstance(result, (list, tuple)):
                    span.set_attribute(AI_RAG_NUM_RESULTS, len(result))

                return result

        return cast(F, wrapper)
    return decorator


def trace_agent(
    agent_name: str = "unknown",
    tracer: Optional[AITracer] = None,
) -> Callable[[F], F]:
    """Decorator to trace agent decision functions.

    Automatically records agent name, timing, and action taken.

    Args:
        agent_name: Name of the agent making the decision.
        tracer: Specific tracer instance (uses default if None).

    Example::

        @trace_agent(agent_name="router")
        def route_request(request: dict) -> str:
            return decide_route(request)
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t = tracer or get_tracer()
            attributes: Dict[str, Any] = {
                AI_AGENT_NAME: agent_name,
            }

            with t.span(
                func.__name__, kind=SpanKind.AGENT_DECISION, attributes=attributes
            ) as span:
                result = func(*args, **kwargs)

                # Record action if result is a string
                if isinstance(result, str):
                    span.set_attribute(AI_AGENT_ACTION, result[:500])

                return result

        return cast(F, wrapper)
    return decorator


def trace_tool(
    tool_name: str = "unknown",
    capture_input: bool = False,
    capture_output: bool = False,
    tracer: Optional[AITracer] = None,
) -> Callable[[F], F]:
    """Decorator to trace tool call functions.

    Automatically records tool name, timing, and optionally input/output.

    Args:
        tool_name: Name of the tool being called.
        capture_input: Whether to capture function arguments as attributes.
        capture_output: Whether to capture the return value as an attribute.
        tracer: Specific tracer instance (uses default if None).

    Example::

        @trace_tool(tool_name="web_search", capture_output=True)
        def search(query: str) -> list:
            return web_search_api(query)
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t = tracer or get_tracer()
            attributes: Dict[str, Any] = {
                AI_TOOL_NAME: tool_name,
            }

            if capture_input:
                input_repr = ", ".join(
                    [repr(a)[:200] for a in args]
                    + [f"{k}={repr(v)[:200]}" for k, v in kwargs.items()]
                )
                attributes[AI_TOOL_INPUT] = input_repr[:1000]

            start = time.time()
            with t.span(func.__name__, kind=SpanKind.TOOL_CALL, attributes=attributes) as span:
                result = func(*args, **kwargs)

                duration_ms = (time.time() - start) * 1000
                span.set_attribute(AI_TOOL_DURATION_MS, round(duration_ms, 2))

                if capture_output and result is not None:
                    span.set_attribute(AI_TOOL_OUTPUT, str(result)[:1000])

                return result

        return cast(F, wrapper)
    return decorator
