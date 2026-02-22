# otelai

**OpenTelemetry-compatible instrumentation for AI/ML pipelines.**

Trace LLM calls, RAG retrievals, agent decisions, and model inference with semantic conventions for AI observability — without requiring the full OpenTelemetry SDK.

## The Problem

AI/ML pipelines are opaque. When your RAG system returns bad answers, your agent loops endlessly, or your LLM costs spike, you need visibility into what happened and why. Traditional APM tools don't understand AI-specific operations like token usage, retrieval quality, or agent decision chains.

**otelai** provides lightweight, decorator-based instrumentation purpose-built for AI workloads:

- **Zero-config tracing** — add a decorator and get spans with timing, token counts, and status
- **No heavy dependencies** — works without the full OpenTelemetry SDK (but exports OTel-compatible data)
- **AI-native semantics** — built-in attribute conventions for LLMs, RAG, agents, embeddings, and tools
- **Cost tracking** — estimate spend per model with built-in pricing tables
- **Multiple export formats** — JSON (OTLP-compatible), JSONL files, console pretty-print

## Installation

```bash
pip install otelai
```

Or from source:

```bash
git clone https://github.com/cwccie/otelai.git
cd otelai
pip install -e ".[dev]"
```

## Quick Start

### Decorator-based tracing

```python
from otelai import trace_llm, trace_retrieval, trace_agent, AITracer, SpanKind

tracer = AITracer(service_name="my-ai-app")

@trace_llm(model="gpt-4", provider="openai", tracer=tracer)
def ask_gpt(prompt: str) -> dict:
    # Your LLM call here
    return {"text": "Hello!", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

@trace_retrieval(source="qdrant", tracer=tracer)
def search_docs(query: str) -> list:
    # Your retrieval logic here
    return [{"text": "relevant doc", "score": 0.95}]

@trace_agent(agent_name="router", tracer=tracer)
def route_request(request: dict) -> str:
    # Your routing logic here
    return "search_and_answer"

# Functions are automatically traced when called
answer = ask_gpt("What is observability?")
docs = search_docs("observability definition")
action = route_request({"query": "explain traces"})
```

### Context manager for custom spans

```python
with tracer.span("rag_pipeline", kind=SpanKind.CHAIN) as pipeline:
    docs = search_docs("my query")
    pipeline.set_attribute("ai.rag.num_results", len(docs))

    answer = ask_gpt(f"Given {docs}, answer the question")
    pipeline.set_attribute("ai.total.tokens", 150)
```

### Export traces

```python
from otelai import JsonExporter, FileExporter, ConsoleExporter

# Pretty-print to console
console = ConsoleExporter(verbose=True)
tracer.add_exporter(console)

# Save to JSONL file
file_exp = FileExporter("traces.jsonl")
tracer.add_exporter(file_exp)

# Get OTLP-compatible JSON
json_exp = JsonExporter(service_name="my-app")
json_str = json_exp.export(tracer.get_completed_spans())
```

### Aggregate metrics

```python
from otelai import AIMetrics

metrics = AIMetrics()
metrics.record_spans(tracer.get_completed_spans())
summary = metrics.summarize()

print(f"Total LLM calls: {summary.total_llm_calls}")
print(f"Total tokens: {summary.total_tokens}")
print(f"Avg latency: {summary.avg_latency_ms:.1f}ms")
print(f"Error rate: {summary.error_rate:.1%}")
print(f"Estimated cost: ${summary.total_cost_usd:.4f}")
```

### CLI

```bash
# View traces from a file
otelai view traces.jsonl

# View with all attributes
otelai view --verbose traces.jsonl

# Filter by span kind
otelai view --kind llm_call traces.jsonl

# Aggregate statistics
otelai stats traces.jsonl

# Stats as JSON
otelai stats --json-output traces.jsonl
```

## Semantic Attributes

otelai follows emerging OpenTelemetry semantic conventions for AI:

| Attribute | Description |
|-----------|-------------|
| `ai.model.name` | Model identifier (e.g., "gpt-4") |
| `ai.model.provider` | Provider name (e.g., "openai") |
| `ai.prompt.tokens` | Input token count |
| `ai.completion.tokens` | Output token count |
| `ai.total.tokens` | Total token count |
| `ai.rag.source` | Retrieval source name |
| `ai.rag.query` | Search query text |
| `ai.rag.num_results` | Number of retrieved documents |
| `ai.agent.name` | Agent identifier |
| `ai.agent.action` | Action taken by agent |
| `ai.tool.name` | Tool identifier |

See `otelai.attributes` for the full list of 40+ attribute constants.

## Span Kinds

| Kind | Use Case |
|------|----------|
| `LLM_CALL` | Language model inference |
| `RAG_RETRIEVAL` | Vector search / document retrieval |
| `AGENT_DECISION` | Agent routing / planning |
| `EMBEDDING` | Text embedding generation |
| `TOOL_CALL` | External tool invocation |
| `CHAIN` | Multi-step pipeline |

## Architecture

otelai is a **lightweight tracing abstraction** that does not depend on `opentelemetry-sdk` or `opentelemetry-api`. It implements span-based tracing with OTLP-compatible export, so you can:

1. Use otelai standalone for AI-specific observability
2. Export to OTLP JSON and feed into any OTel collector
3. Integrate with existing OTel instrumentation in your stack

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest -v

# Run with coverage
pytest --cov=otelai --cov-report=term-missing

# Lint
ruff check src/ tests/
```

## License

MIT License - Copyright (c) 2026 Corey Wade
