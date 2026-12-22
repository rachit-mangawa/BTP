"""3-Tier Cascade decision layers: Tier 0 (Index), Tier 1 (Laya), Tier 2 (LLM), Validation, Cascade."""
from __future__ import annotations

from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.rate_limit import RateLimiter, retry_on_rate_limit
from cascade_qos.tiers.tier0_index import IndexHit, SemanticIndex, SentenceTransformerEmbedder
from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel, build_system1_from_config
from cascade_qos.tiers.tier1_laya import ATTRIBUTE_DESCRIPTIONS, STRATEGY_CRITERIA, LayaDecisionModel
from cascade_qos.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES, LocalEmbeddingTier1
from cascade_qos.tiers.backends import (
    AnthropicBackend,
    MockBackend,
    OllamaBackend,
    OpenAIBackend,
    build_backend_from_config,
)
from cascade_qos.tiers.memory import (
    MemoryRecord,
    MemoryStore,
    format_digest,
    make_record,
    new_record_id,
    summarize_pool,
)
from cascade_qos.tiers.reasoners import (
    AgentController,
    ClassificationReasoner,
    DirectWeightReasoner,
    LLMOutputParseError,
    ReasoningStrategy,
    parse_llm_json,
)
from cascade_qos.tiers.validation import (
    DEFAULT_TOOL_MENU,
    DEGENERATE_SINGLE_ATTR_THRESHOLD,
    ValidationResult,
    default_degenerate_threshold,
    validate_agent_output,
)

__all__ = [
    "IndexHit",
    "SemanticIndex",
    "SentenceTransformerEmbedder",
    "ATTRIBUTE_DESCRIPTIONS",
    "STRATEGY_CRITERIA",
    "LayaDecisionModel",
    "GeminiDecisionModel",
    "LocalEmbeddingTier1",
    "DEFAULT_CLOUD_IAAS_ARCHETYPES",
    "build_system1_from_config",
    "RateLimiter",
    "retry_on_rate_limit",
    "DEGENERATE_SINGLE_ATTR_THRESHOLD",
    "ValidationResult",
    "default_degenerate_threshold",
    "validate_agent_output",
    "DEFAULT_TOOL_MENU",
    "AgentController",
    "AnthropicBackend",
    "OpenAIBackend",
    "OllamaBackend",
    "MockBackend",
    "build_backend_from_config",
    "ReasoningStrategy",
    "DirectWeightReasoner",
    "ClassificationReasoner",
    "LLMOutputParseError",
    "parse_llm_json",
    "MemoryRecord",
    "MemoryStore",
    "make_record",
    "new_record_id",
    "format_digest",
    "summarize_pool",
    "CascadeController",
]
