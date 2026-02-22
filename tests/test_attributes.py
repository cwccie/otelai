"""Tests for semantic attribute constants."""

from __future__ import annotations

from otelai.attributes import (
    AGENT_ATTRIBUTES,
    AI_AGENT_ACTION,
    AI_AGENT_NAME,
    AI_AGENT_REASONING,
    AI_AGENT_STEP,
    AI_CHAIN_NAME,
    AI_CHAIN_STEP_COUNT,
    AI_CHAIN_TYPE,
    AI_COMPLETION_TOKENS,
    AI_COST_COMPLETION,
    AI_COST_CURRENCY,
    AI_COST_PROMPT,
    AI_COST_TOTAL,
    AI_EMBEDDING_DIMENSIONS,
    AI_EMBEDDING_INPUT_COUNT,
    AI_EMBEDDING_MODEL,
    AI_ERROR_MESSAGE,
    AI_ERROR_TYPE,
    AI_MODEL_MAX_TOKENS,
    AI_MODEL_NAME,
    AI_MODEL_PROVIDER,
    AI_MODEL_TEMPERATURE,
    AI_MODEL_TOP_P,
    AI_MODEL_VERSION,
    AI_PROMPT_TOKENS,
    AI_RAG_NUM_RESULTS,
    AI_RAG_QUERY,
    AI_RAG_SIMILARITY_THRESHOLD,
    AI_RAG_SOURCE,
    AI_RAG_STRATEGY,
    AI_RAG_TOP_K,
    AI_TOOL_DURATION_MS,
    AI_TOOL_INPUT,
    AI_TOOL_NAME,
    AI_TOOL_OUTPUT,
    AI_TOTAL_TOKENS,
    ALL_ATTRIBUTES,
    MODEL_ATTRIBUTES,
    RAG_ATTRIBUTES,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_UNSET,
    TOKEN_ATTRIBUTES,
    TOOL_ATTRIBUTES,
)


class TestAttributeValues:
    """Verify attribute string values follow conventions."""

    def test_model_attributes_prefix(self):
        assert AI_MODEL_NAME.startswith("ai.model.")
        assert AI_MODEL_PROVIDER.startswith("ai.model.")
        assert AI_MODEL_VERSION.startswith("ai.model.")
        assert AI_MODEL_TEMPERATURE.startswith("ai.model.")
        assert AI_MODEL_MAX_TOKENS.startswith("ai.model.")
        assert AI_MODEL_TOP_P.startswith("ai.model.")

    def test_token_attributes_prefix(self):
        assert AI_PROMPT_TOKENS.startswith("ai.")
        assert AI_COMPLETION_TOKENS.startswith("ai.")
        assert AI_TOTAL_TOKENS.startswith("ai.")

    def test_rag_attributes_prefix(self):
        assert AI_RAG_SOURCE.startswith("ai.rag.")
        assert AI_RAG_NUM_RESULTS.startswith("ai.rag.")
        assert AI_RAG_QUERY.startswith("ai.rag.")
        assert AI_RAG_STRATEGY.startswith("ai.rag.")
        assert AI_RAG_SIMILARITY_THRESHOLD.startswith("ai.rag.")
        assert AI_RAG_TOP_K.startswith("ai.rag.")

    def test_agent_attributes_prefix(self):
        assert AI_AGENT_NAME.startswith("ai.agent.")
        assert AI_AGENT_ACTION.startswith("ai.agent.")
        assert AI_AGENT_REASONING.startswith("ai.agent.")
        assert AI_AGENT_STEP.startswith("ai.agent.")

    def test_tool_attributes_prefix(self):
        assert AI_TOOL_NAME.startswith("ai.tool.")
        assert AI_TOOL_INPUT.startswith("ai.tool.")
        assert AI_TOOL_OUTPUT.startswith("ai.tool.")
        assert AI_TOOL_DURATION_MS.startswith("ai.tool.")

    def test_cost_attributes_prefix(self):
        assert AI_COST_PROMPT.startswith("ai.cost.")
        assert AI_COST_COMPLETION.startswith("ai.cost.")
        assert AI_COST_TOTAL.startswith("ai.cost.")
        assert AI_COST_CURRENCY.startswith("ai.cost.")

    def test_embedding_attributes_prefix(self):
        assert AI_EMBEDDING_MODEL.startswith("ai.embedding.")
        assert AI_EMBEDDING_DIMENSIONS.startswith("ai.embedding.")
        assert AI_EMBEDDING_INPUT_COUNT.startswith("ai.embedding.")

    def test_chain_attributes_prefix(self):
        assert AI_CHAIN_NAME.startswith("ai.chain.")
        assert AI_CHAIN_TYPE.startswith("ai.chain.")
        assert AI_CHAIN_STEP_COUNT.startswith("ai.chain.")

    def test_error_attributes_prefix(self):
        assert AI_ERROR_TYPE.startswith("ai.error.")
        assert AI_ERROR_MESSAGE.startswith("ai.error.")


class TestStatusValues:
    """Verify status constant values."""

    def test_status_ok(self):
        assert STATUS_OK == "ok"

    def test_status_error(self):
        assert STATUS_ERROR == "error"

    def test_status_unset(self):
        assert STATUS_UNSET == "unset"


class TestAttributeGroups:
    """Verify attribute groupings."""

    def test_model_attributes_group(self):
        assert AI_MODEL_NAME in MODEL_ATTRIBUTES
        assert AI_MODEL_PROVIDER in MODEL_ATTRIBUTES
        assert len(MODEL_ATTRIBUTES) == 6

    def test_token_attributes_group(self):
        assert AI_PROMPT_TOKENS in TOKEN_ATTRIBUTES
        assert AI_COMPLETION_TOKENS in TOKEN_ATTRIBUTES
        assert AI_TOTAL_TOKENS in TOKEN_ATTRIBUTES
        assert len(TOKEN_ATTRIBUTES) == 3

    def test_rag_attributes_group(self):
        assert AI_RAG_SOURCE in RAG_ATTRIBUTES
        assert AI_RAG_QUERY in RAG_ATTRIBUTES
        assert len(RAG_ATTRIBUTES) == 6

    def test_agent_attributes_group(self):
        assert AI_AGENT_NAME in AGENT_ATTRIBUTES
        assert AI_AGENT_ACTION in AGENT_ATTRIBUTES
        assert len(AGENT_ATTRIBUTES) == 5

    def test_tool_attributes_group(self):
        assert AI_TOOL_NAME in TOOL_ATTRIBUTES
        assert len(TOOL_ATTRIBUTES) == 4

    def test_all_attributes_superset(self):
        assert MODEL_ATTRIBUTES.issubset(ALL_ATTRIBUTES)
        assert TOKEN_ATTRIBUTES.issubset(ALL_ATTRIBUTES)
        assert RAG_ATTRIBUTES.issubset(ALL_ATTRIBUTES)
        assert AGENT_ATTRIBUTES.issubset(ALL_ATTRIBUTES)
        assert TOOL_ATTRIBUTES.issubset(ALL_ATTRIBUTES)

    def test_no_duplicate_values(self):
        all_values = list(ALL_ATTRIBUTES)
        assert len(all_values) == len(set(all_values)), "Duplicate attribute values found"

    def test_all_attributes_are_strings(self):
        for attr in ALL_ATTRIBUTES:
            assert isinstance(attr, str)
            assert "." in attr  # All should be dotted notation
