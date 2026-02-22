"""Semantic attribute constants for AI/ML observability.

Follows emerging OpenTelemetry semantic conventions for AI operations.
These constants provide standardized attribute keys for instrumenting
LLM calls, RAG retrievals, agent decisions, and related AI operations.
"""

from typing import Final

# --- Model Attributes ---
AI_MODEL_NAME: Final[str] = "ai.model.name"
AI_MODEL_PROVIDER: Final[str] = "ai.model.provider"
AI_MODEL_VERSION: Final[str] = "ai.model.version"
AI_MODEL_TEMPERATURE: Final[str] = "ai.model.temperature"
AI_MODEL_MAX_TOKENS: Final[str] = "ai.model.max_tokens"
AI_MODEL_TOP_P: Final[str] = "ai.model.top_p"

# --- Token Attributes ---
AI_PROMPT_TOKENS: Final[str] = "ai.prompt.tokens"
AI_COMPLETION_TOKENS: Final[str] = "ai.completion.tokens"
AI_TOTAL_TOKENS: Final[str] = "ai.total.tokens"

# --- Cost Attributes ---
AI_COST_PROMPT: Final[str] = "ai.cost.prompt"
AI_COST_COMPLETION: Final[str] = "ai.cost.completion"
AI_COST_TOTAL: Final[str] = "ai.cost.total"
AI_COST_CURRENCY: Final[str] = "ai.cost.currency"

# --- Prompt/Completion Attributes ---
AI_PROMPT_TEXT: Final[str] = "ai.prompt.text"
AI_COMPLETION_TEXT: Final[str] = "ai.completion.text"
AI_SYSTEM_PROMPT: Final[str] = "ai.system.prompt"

# --- RAG Attributes ---
AI_RAG_SOURCE: Final[str] = "ai.rag.source"
AI_RAG_NUM_RESULTS: Final[str] = "ai.rag.num_results"
AI_RAG_QUERY: Final[str] = "ai.rag.query"
AI_RAG_STRATEGY: Final[str] = "ai.rag.strategy"
AI_RAG_SIMILARITY_THRESHOLD: Final[str] = "ai.rag.similarity_threshold"
AI_RAG_TOP_K: Final[str] = "ai.rag.top_k"

# --- Agent Attributes ---
AI_AGENT_NAME: Final[str] = "ai.agent.name"
AI_AGENT_ACTION: Final[str] = "ai.agent.action"
AI_AGENT_REASONING: Final[str] = "ai.agent.reasoning"
AI_AGENT_STEP: Final[str] = "ai.agent.step"
AI_AGENT_TOTAL_STEPS: Final[str] = "ai.agent.total_steps"

# --- Tool Attributes ---
AI_TOOL_NAME: Final[str] = "ai.tool.name"
AI_TOOL_INPUT: Final[str] = "ai.tool.input"
AI_TOOL_OUTPUT: Final[str] = "ai.tool.output"
AI_TOOL_DURATION_MS: Final[str] = "ai.tool.duration_ms"

# --- Embedding Attributes ---
AI_EMBEDDING_MODEL: Final[str] = "ai.embedding.model"
AI_EMBEDDING_DIMENSIONS: Final[str] = "ai.embedding.dimensions"
AI_EMBEDDING_INPUT_COUNT: Final[str] = "ai.embedding.input_count"

# --- Chain Attributes ---
AI_CHAIN_NAME: Final[str] = "ai.chain.name"
AI_CHAIN_TYPE: Final[str] = "ai.chain.type"
AI_CHAIN_STEP_COUNT: Final[str] = "ai.chain.step_count"

# --- Error Attributes ---
AI_ERROR_TYPE: Final[str] = "ai.error.type"
AI_ERROR_MESSAGE: Final[str] = "ai.error.message"

# --- Status Values ---
STATUS_OK: Final[str] = "ok"
STATUS_ERROR: Final[str] = "error"
STATUS_UNSET: Final[str] = "unset"


# Convenience groupings for validation and discovery
MODEL_ATTRIBUTES: Final[frozenset] = frozenset({
    AI_MODEL_NAME, AI_MODEL_PROVIDER, AI_MODEL_VERSION,
    AI_MODEL_TEMPERATURE, AI_MODEL_MAX_TOKENS, AI_MODEL_TOP_P,
})

TOKEN_ATTRIBUTES: Final[frozenset] = frozenset({
    AI_PROMPT_TOKENS, AI_COMPLETION_TOKENS, AI_TOTAL_TOKENS,
})

RAG_ATTRIBUTES: Final[frozenset] = frozenset({
    AI_RAG_SOURCE, AI_RAG_NUM_RESULTS, AI_RAG_QUERY,
    AI_RAG_STRATEGY, AI_RAG_SIMILARITY_THRESHOLD, AI_RAG_TOP_K,
})

AGENT_ATTRIBUTES: Final[frozenset] = frozenset({
    AI_AGENT_NAME, AI_AGENT_ACTION, AI_AGENT_REASONING,
    AI_AGENT_STEP, AI_AGENT_TOTAL_STEPS,
})

TOOL_ATTRIBUTES: Final[frozenset] = frozenset({
    AI_TOOL_NAME, AI_TOOL_INPUT, AI_TOOL_OUTPUT, AI_TOOL_DURATION_MS,
})

ALL_ATTRIBUTES: Final[frozenset] = (
    MODEL_ATTRIBUTES | TOKEN_ATTRIBUTES | RAG_ATTRIBUTES
    | AGENT_ATTRIBUTES | TOOL_ATTRIBUTES
    | frozenset({
        AI_COST_PROMPT, AI_COST_COMPLETION, AI_COST_TOTAL, AI_COST_CURRENCY,
        AI_PROMPT_TEXT, AI_COMPLETION_TEXT, AI_SYSTEM_PROMPT,
        AI_EMBEDDING_MODEL, AI_EMBEDDING_DIMENSIONS, AI_EMBEDDING_INPUT_COUNT,
        AI_CHAIN_NAME, AI_CHAIN_TYPE, AI_CHAIN_STEP_COUNT,
        AI_ERROR_TYPE, AI_ERROR_MESSAGE,
    })
)
