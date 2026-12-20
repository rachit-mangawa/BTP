"""Tier 2 LLM backward-compatible re-export shim."""
from __future__ import annotations

from cascade_qos.tiers.backends import (
    _OPENAI_COMPAT_DEFAULTS,
    AnthropicBackend,
    MockBackend,
    OllamaBackend,
    OpenAIBackend,
    build_backend_from_config,
)
from cascade_qos.tiers.memory import (
    MemoryRecord,
    MemoryStore,
    _outlier_row_fraction,
    format_digest,
    make_record,
    new_record_id,
    summarize_pool,
)
from cascade_qos.tiers.reasoners import (
    CLASSIFICATION_SYSTEM_PROMPT,
    SYSTEM_PROMPT_TEMPLATE,
    USER_PROMPT_TEMPLATE,
    AgentController,
    ClassificationReasoner,
    DirectWeightReasoner,
    LLMOutputParseError,
    ReasoningStrategy,
    _default_cloud_iaas_seen_archetypes,
    _format_archetype_anchors,
    _sync_tool_menu_prompt,
    build_prompt,
    parse_llm_json,
)
from cascade_qos.tiers.tier2_cache import (
    CachedTier2Response,
    SQLiteCache,
    Tier2LLMCache,
)
from cascade_qos.tiers.validation import DEFAULT_TOOL_MENU, ValidationResult, validate_agent_output
from cascade_qos.types import (
    CLOUD_IAAS_ATTRIBUTE_COLUMNS,
    AgentDecision,
    CandidatePool,
    LLMBackend,
    PoolPerception,
)

__all__ = [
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
    "SYSTEM_PROMPT_TEMPLATE",
    "USER_PROMPT_TEMPLATE",
    "CLASSIFICATION_SYSTEM_PROMPT",
    "build_prompt",
    "parse_llm_json",
    "MemoryRecord",
    "MemoryStore",
    "make_record",
    "new_record_id",
    "format_digest",
    "summarize_pool",
    "SQLiteCache",
    "CachedTier2Response",
    "Tier2LLMCache",
]
