"""Tier 2 prompt builders, JSON parsers, reasoning strategies, and AgentController."""
from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, ValidationError

from scripts.data.tasks import (
    CLOUD_IAAS_LOOKUP_TABLE,
    CLOUD_IAAS_TASK_PROFILES,
    TASK_LOOKUP_TABLE,
    get_lookup_weights,
)
from scripts.mcdm.dispatch import score_pool
from scripts.tiers.memory import MemoryStore, format_digest, make_record, summarize_pool
from scripts.tiers.tier2_cache import SQLiteCache
from scripts.tiers.validation import DEFAULT_TOOL_MENU, ValidationResult, validate_agent_output
from scripts.types import (
    CLOUD_IAAS_ATTRIBUTE_COLUMNS,
    AgentDecision,
    CandidatePool,
    LLMBackend,
    PoolPerception,
)


class LLMOutputParseError(Exception):
    def __init__(self, message: str, raw_text: str):
        super().__init__(message)
        self.raw_text = raw_text


SYSTEM_PROMPT_TEMPLATE = """You = agent reasoner.

Decide 2 things:
1. QoS weights (0-1, sum to 1).
2. 1 strategy from menu.

DO NOT RANK. Output JSON only. No invented attrs/strategies.

Attrs (use exactly these): {attribute_list}

Strategies (pick 1):
- "weighted_sum": Linear. Good when no sharp trade-offs.
- "topsis": Geometric distance to ideal. Good for well-rounded candidates.
- "skyline_then_topsis": Pareto filter -> TOPSIS. Good for large pools to drop dominated candidates first.

Output strictly JSON:
{{
  "weights": {{"attr": <float>, ...}},
  "strategy": "<strategy_name>",
  "justification": "<reason>"
}}
"""

USER_PROMPT_TEMPLATE = """Task:
\"\"\"{task_description}\"\"\"

Pool:
{perception_text}

{memory_digest_section}Output JSON now."""


def _sync_tool_menu_prompt(prompt: str, tool_menu: Sequence[str]) -> str:
    if set(tool_menu) != set(DEFAULT_TOOL_MENU):
        lines = "\n".join(f'- "{t}"' for t in tool_menu)
        return re.sub(
            r"Strategies \(pick 1\):.*?Output strictly JSON:",
            f"Strategies (pick 1):\n{lines}\n\nOutput strictly JSON:",
            prompt,
            flags=re.DOTALL,
        )
    return prompt


def build_prompt(
    task_description: str,
    perception: PoolPerception,
    attribute_cols: Sequence[str],
    memory_digest: str = "",
    tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
) -> Tuple[str, str]:
    system_prompt = _sync_tool_menu_prompt(
        SYSTEM_PROMPT_TEMPLATE.format(attribute_list=", ".join(attribute_cols)),
        tool_menu,
    )
    memory_section = f"Past valid JSON examples:\n{memory_digest}\n\n" if memory_digest.strip() else ""
    user_prompt = USER_PROMPT_TEMPLATE.format(
        task_description=task_description,
        perception_text=perception.to_prompt_text(),
        memory_digest_section=memory_section,
    )
    return system_prompt, user_prompt


class IntentOutputSchema(BaseModel):
    """Pydantic schema for validating and coercing parsed Tier 2 LLM JSON output."""

    model_config = ConfigDict(extra="ignore")
    weights: Optional[Dict[str, float]] = None
    archetype_weights: Optional[Dict[str, float]] = None
    strategy: str = "topsis"
    justification: str = ""
    confidence: Optional[float] = None


def parse_llm_json(raw_text: str) -> dict:
    # Strip <think>...</think> reasoning blocks so braces inside reasoning don't break JSON extraction
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    candidates = [text]
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        candidates.insert(0, fence_match.group(1))
    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as e:
            last_error = e
            continue
        if isinstance(parsed, dict):
            try:
                validated = IntentOutputSchema.model_validate(parsed)
                out = dict(parsed)
                out.update(validated.model_dump(exclude_none=True))
                return out
            except ValidationError as e:
                last_error = e
                continue
        last_error = ValueError(f"parsed JSON is not an object: {type(parsed)}")

    raise LLMOutputParseError(
        f"Could not parse a JSON object from response (last error: {last_error!r})",
        raw_text=raw_text,
    )


class ReasoningStrategy(Protocol):
    def decide(
        self,
        backend: LLMBackend,
        task_description: str,
        perception: PoolPerception,
        attribute_cols: Sequence[str],
        memory_digest: str = "",
        tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
    ) -> Tuple[dict, str, dict]: ...


def _default_cloud_iaas_seen_archetypes() -> Dict[str, Dict[str, Any]]:
    return {
        p.key: {
            "name": p.name,
            "description": p.description,
            "weights": dict(CLOUD_IAAS_LOOKUP_TABLE[p.key]),
        }
        for p in CLOUD_IAAS_TASK_PROFILES
    }


def _format_archetype_anchors(
    archetypes: Dict[str, Dict[str, Any]],
    attribute_cols: Sequence[str],
) -> str:
    lines: list[str] = []
    for key, entry in archetypes.items():
        raw_w = entry.get("weights", {})
        cleaned = {c: max(0.0, float(raw_w.get(c, 0.0))) for c in attribute_cols}
        total = sum(cleaned.values())
        if total <= 0.0:
            continue
        norm_w = {c: round(v / total, 4) for c, v in cleaned.items()}
        name = str(entry.get("name", key))
        desc = str(entry.get("description", "")).strip()
        lines.append(f"- {name} ({key}): {desc} | reference_weights={json.dumps(norm_w)}")
    return "\n".join(lines)


class DirectWeightReasoner:
    def __init__(self, archetypes: Optional[Dict[str, Dict[str, Any]]] = None, max_parse_retries: int = 0) -> None:
        self.archetypes = archetypes
        self.max_parse_retries = max_parse_retries

    def _archetype_dict(self, attribute_cols: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        if self.archetypes is not None:
            return self.archetypes
        if set(attribute_cols) == set(CLOUD_IAAS_ATTRIBUTE_COLUMNS):
            return _default_cloud_iaas_seen_archetypes()
        return {}

    def _resolve_anchors(self, attribute_cols: Sequence[str]) -> str:
        arch = self._archetype_dict(attribute_cols)
        return _format_archetype_anchors(arch, attribute_cols) if arch else ""

    @staticmethod
    def _blend_archetypes(
        raw_arch_w: Dict[str, Any],
        arch_dict: Dict[str, Dict[str, Any]],
        attribute_cols: Sequence[str],
        raw_text: str,
    ) -> Dict[str, float]:
        if not raw_arch_w:
            raise LLMOutputParseError("Empty 'archetype_weights' object", raw_text=raw_text)
        coeffs: Dict[str, float] = {}
        for k, v in raw_arch_w.items():
            if k not in arch_dict:
                raise LLMOutputParseError(f"Unknown archetype {k!r} in 'archetype_weights'", raw_text=raw_text)
            try:
                val = float(v)
            except (TypeError, ValueError) as exc:
                raise LLMOutputParseError(f"Non-numeric coefficient for {k!r}", raw_text=raw_text) from exc
            if not math.isfinite(val):
                raise LLMOutputParseError(f"Non-finite coefficient for {k!r}", raw_text=raw_text)
            if val > 0.0:
                coeffs[k] = val
        c_sum = sum(coeffs.values())
        if c_sum <= 0.0:
            raise LLMOutputParseError("All archetype coefficients are zero or negative", raw_text=raw_text)
        blended = {c: 0.0 for c in attribute_cols}
        for k, coef in coeffs.items():
            alpha = coef / c_sum
            ref_w = arch_dict[k].get("weights", {})
            ref_clean = {c: max(0.0, float(ref_w.get(c, 0.0))) for c in attribute_cols}
            ref_tot = sum(ref_clean.values())
            if ref_tot > 0.0:
                for c in attribute_cols:
                    blended[c] += alpha * (ref_clean[c] / ref_tot)
        tot = sum(blended.values())
        if tot <= 0.0:
            raise LLMOutputParseError("Blended weights summed to zero", raw_text=raw_text)
        return {c: v / tot for c, v in blended.items()}

    def decide(
        self,
        backend: LLMBackend,
        task_description: str,
        perception: PoolPerception,
        attribute_cols: Sequence[str],
        memory_digest: str = "",
        tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
        tier1_proposal: Optional[Tuple[str, float]] = None,
    ) -> Tuple[dict, str, dict]:
        system_prompt, user_prompt = build_prompt(
            task_description, perception, attribute_cols, memory_digest, tool_menu
        )
        arch_dict = self._archetype_dict(attribute_cols)
        anchors_text = _format_archetype_anchors(arch_dict, attribute_cols) if arch_dict else ""
        if anchors_text:
            anchor_block = (
                "\n\nSeen Reference Archetypes:\n"
                f"{anchors_text}\n\n"
                "Convex Archetype Blending Rules:\n"
                "- Output a sparse convex combination of 1 to 3 seen archetypes in strict JSON:\n"
                '  {"archetype_weights": {"<seen_archetype>": <float>, ...}, "strategy": "weighted_sum", "justification": "<brief>"}\n'
                "- Single-intent query -> put 1.0 on the single matching archetype.\n"
                "- Compound / multi-constraint query -> split weights across the 2-3 relevant archetypes (e.g. 0.55/0.45 or 0.50/0.30/0.20).\n"
                "- Use ONLY keys from the Seen Reference Archetypes list above; coefficients must be positive and sum to 1.0."
            )
            system_prompt = f"{system_prompt}{anchor_block}"
        if tier1_proposal is not None:
            t1_key, t1_conf = tier1_proposal
            user_prompt = f"{user_prompt}\nTier 1 initial proposal: {t1_key} (confidence={t1_conf:.3f})."

        if arch_dict:
            arch_props = {k: {"type": "number"} for k in arch_dict}
            json_schema: Dict[str, Any] = {
                "type": "object",
                "properties": {
                    "archetype_weights": {
                        "type": "object",
                        "properties": arch_props,
                        "required": list(arch_dict.keys()),
                        "additionalProperties": False,
                    },
                    "strategy": {"type": "string"},
                    "justification": {"type": "string"},
                },
                "required": ["archetype_weights", "strategy", "justification"],
                "additionalProperties": False,
            }
        else:
            weight_props = {c: {"type": "number"} for c in attribute_cols}
            json_schema = {
                "type": "object",
                "properties": {
                    "weights": {
                        "type": "object",
                        "properties": weight_props,
                        "required": list(attribute_cols),
                        "additionalProperties": False,
                    },
                    "strategy": {"type": "string"},
                    "justification": {"type": "string"},
                },
                "required": ["weights", "strategy", "justification"],
                "additionalProperties": False,
            }

        last_exc: Optional[LLMOutputParseError] = None
        for _ in range(1 + self.max_parse_retries):
            raw_text, usage_dict = backend.complete(system_prompt, user_prompt, json_schema=json_schema)
            try:
                parsed = parse_llm_json(raw_text)
                if arch_dict and isinstance(parsed.get("archetype_weights"), dict):
                    parsed["weights"] = self._blend_archetypes(
                        parsed["archetype_weights"], arch_dict, attribute_cols, raw_text
                    )
                    return parsed, raw_text, usage_dict
                raw_w = parsed.get("weights")
                if not isinstance(raw_w, dict):
                    raise LLMOutputParseError("Missing 'archetype_weights' or 'weights' in JSON response", raw_text=raw_text)
                cleaned: Dict[str, float] = {}
                for c in attribute_cols:
                    if c not in raw_w:
                        raise LLMOutputParseError(f"Missing attribute {c!r} in 'weights'", raw_text=raw_text)
                    try:
                        val = float(raw_w[c])
                    except (TypeError, ValueError) as exc:
                        raise LLMOutputParseError(f"Non-numeric weight for {c!r}", raw_text=raw_text) from exc
                    if not math.isfinite(val):
                        raise LLMOutputParseError(f"Non-finite weight for {c!r}", raw_text=raw_text)
                    cleaned[c] = max(0.0, val)
                total = sum(cleaned.values())
                if total <= 0.0:
                    raise LLMOutputParseError("All weights are zero or negative", raw_text=raw_text)
                parsed["weights"] = {c: v / total for c, v in cleaned.items()}
                return parsed, raw_text, usage_dict
            except LLMOutputParseError as exc:
                last_exc = exc
        raise last_exc  # type: ignore[misc]


CLASSIFICATION_SYSTEM_PROMPT = """You = agent reasoner.

Decide 2 things:
1. Category from list.
2. 1 strategy from menu.

DO NOT RANK. Output JSON only. No invented categories.

Categories (pick 1):
{categories}

Strategies (pick 1):
- "weighted_sum": Linear. Good when no sharp trade-offs.
- "topsis": Geometric distance to ideal. Good for well-rounded candidates.
- "skyline_then_topsis": Pareto filter -> TOPSIS. Good for large pools to drop dominated candidates first.

Output strictly JSON:
{{
  "category": "<category_name>",
  "strategy": "<strategy_name>",
  "justification": "<reason>"
}}
"""


class ClassificationReasoner:
    def decide(
        self,
        backend: LLMBackend,
        task_description: str,
        perception: PoolPerception,
        attribute_cols: Sequence[str],
        memory_digest: str = "",
        tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
    ) -> Tuple[dict, str, dict]:
        categories = "\n".join(f"- {k}" for k in TASK_LOOKUP_TABLE.keys())
        system_prompt = _sync_tool_menu_prompt(
            CLASSIFICATION_SYSTEM_PROMPT.format(categories=categories),
            tool_menu,
        )
        memory_section = f"Past valid JSON examples:\n{memory_digest}\n\n" if memory_digest.strip() else ""
        user_prompt = USER_PROMPT_TEMPLATE.format(
            task_description=task_description,
            perception_text=perception.to_prompt_text(),
            memory_digest_section=memory_section,
        )
        json_schema = {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "strategy": {"type": "string"},
                "justification": {"type": "string"},
            },
            "required": ["category", "strategy", "justification"],
        }
        raw_text, usage_dict = backend.complete(system_prompt, user_prompt, json_schema=json_schema)
        parsed = parse_llm_json(raw_text)
        category = parsed.get("category", "")
        weights = get_lookup_weights(category, fallback="global")
        final_dict = {
            "weights": weights,
            "strategy": parsed.get("strategy", ""),
            "justification": parsed.get("justification", ""),
            "category": category,
        }
        return final_dict, raw_text, usage_dict


class AgentController:
    """Tier 2 LLM Agent Controller (Perceive -> Reason -> Act -> Remember)."""

    def __init__(
        self,
        backend: LLMBackend,
        attribute_cols: Sequence[str],
        memory_path: Path | str,
        tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
        k_memory: int = 3,
        reasoning_strategy: Optional[ReasoningStrategy] = None,
    ):
        self.backend = backend
        self.attribute_cols = list(attribute_cols)
        self.memory = MemoryStore(memory_path)
        self.tool_menu = tuple(tool_menu)
        self.k_memory = k_memory
        self.reasoning_strategy = reasoning_strategy or DirectWeightReasoner()
        self._cache_path = Path(memory_path).parent / "llm_cache.db"
        self._cache_lock = threading.Lock()
        self._llm_cache: Optional[SQLiteCache] = None

    def _get_cache(self) -> SQLiteCache:
        with self._cache_lock:
            if self._llm_cache is None:
                self._llm_cache = SQLiteCache(self._cache_path)
            return self._llm_cache

    def decide(
        self,
        task_description: str,
        candidate_pool: CandidatePool,
        strategy_override: Optional[str] = None,
        use_memory: bool = True,
        use_cache: bool = True,
        tier1_proposal: Optional[Tuple[str, float]] = None,
    ) -> AgentDecision:
        perception = summarize_pool(candidate_pool)
        digest = ""
        if use_memory:
            neighbors = self.memory.nearest(perception.to_vector(), k=self.k_memory, query_task=task_description)
            digest = format_digest(neighbors)

        t0 = time.perf_counter()
        api_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        overhead_s = 0.0
        cache_key = json.dumps((task_description, perception.to_prompt_text(), digest))

        cache = self._get_cache() if use_cache else None
        cached_result = cache.get(cache_key) if cache is not None else None
        if cached_result is not None:
            parsed, raw_text, usage_dict = (
                cached_result["parsed"],
                cached_result["raw_text"],
                cached_result["usage_dict"],
            )
            prompt_tokens = usage_dict.get("prompt_tokens", 0)
            completion_tokens = usage_dict.get("completion_tokens", 0)
        else:
            try:
                if tier1_proposal is not None and isinstance(self.reasoning_strategy, DirectWeightReasoner):
                    parsed, raw_text, usage_dict = self.reasoning_strategy.decide(
                        self.backend,
                        task_description,
                        perception,
                        self.attribute_cols,
                        digest,
                        self.tool_menu,
                        tier1_proposal=tier1_proposal,
                    )
                else:
                    parsed, raw_text, usage_dict = self.reasoning_strategy.decide(
                        self.backend, task_description, perception, self.attribute_cols, digest, self.tool_menu
                    )
                api_calls = 1
                overhead_s = float(getattr(self.backend, "last_overhead_seconds", 0.0))
                prompt_tokens = usage_dict.get("prompt_tokens", 0)
                completion_tokens = usage_dict.get("completion_tokens", 0)
                if cache is not None:
                    cache.set(cache_key, {"parsed": parsed, "raw_text": raw_text, "usage_dict": usage_dict})
            except LLMOutputParseError as e:
                parsed, raw_text = None, e.raw_text
                api_calls = 1
                overhead_s = float(getattr(self.backend, "last_overhead_seconds", 0.0))
                if cache is not None:
                    cache.set(
                        cache_key,
                        {"parsed": None, "raw_text": raw_text, "usage_dict": {"prompt_tokens": 0, "completion_tokens": 0}},
                    )
        latency = max(0.0, (time.perf_counter() - t0) - overhead_s)

        validated: ValidationResult = validate_agent_output(
            parsed, task_description, self.attribute_cols, self.tool_menu
        )
        effective_strategy = strategy_override or validated.strategy
        ranking = score_pool(candidate_pool, validated.weights, effective_strategy)

        record = make_record(
            task_description=task_description,
            perception_vector=perception.to_vector(),
            weights=validated.weights,
            strategy=validated.strategy,
            justification=validated.justification,
            fallback_triggered=validated.fallback_triggered,
            fallback_reason=validated.fallback_reason,
        )
        if use_memory:
            self.memory.append(record)

        return AgentDecision(
            record_id=record.record_id,
            task_description=task_description,
            perception=perception,
            weights=validated.weights,
            strategy=effective_strategy,
            justification=validated.justification,
            fallback_triggered=validated.fallback_triggered,
            fallback_reason=validated.fallback_reason,
            ranking=ranking,
            latency_seconds=latency,
            api_calls=api_calls,
            raw_llm_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
