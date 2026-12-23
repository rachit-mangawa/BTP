"""Supervised embedding regressor (Tier 1 baseline) and non-decoupled LLM cascade."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from scripts.data.tasks import CLOUD_IAAS_SPLITS, CloudIaaSTask
from scripts.mcdm.dispatch import score_pool
from scripts.tiers.memory import summarize_pool
from scripts.tiers.reasoners import LLMOutputParseError, build_prompt, parse_llm_json
from scripts.tiers.tier0_index import SentenceTransformerEmbedder
from scripts.tiers.validation import DEFAULT_TOOL_MENU, ValidationResult, validate_agent_output
from scripts.types import (
    CLOUD_IAAS_ATTRIBUTE_COLUMNS,
    CandidatePool,
    Embedder,
    LLMBackend,
    PoolPerception,
    System1Proposal,
)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0.0 else v


def _project_simplex(raw_vec: np.ndarray, attribute_cols: Sequence[str]) -> Dict[str, float]:
    clipped = np.maximum(0.0, np.asarray(raw_vec, dtype=float).ravel())
    total = float(np.sum(clipped))
    if total > 1e-12 and np.isfinite(total):
        normed = clipped / total
        return {c: float(normed[i]) for i, c in enumerate(attribute_cols)}
    n = len(attribute_cols)
    return {c: 1.0 / n for c in attribute_cols} if n > 0 else {}


class SupervisedWeightRegressor:
    """Supervised Ridge/MLP regressor trained on Train split embeddings to predict simplex weights."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        train_tasks: Optional[Sequence[CloudIaaSTask]] = None,
        attribute_cols: Sequence[str] = CLOUD_IAAS_ATTRIBUTE_COLUMNS,
        model_type: Literal["ridge", "mlp"] = "ridge",
        alpha: float = 1.0,
        embedder_model: str = "all-MiniLM-L6-v2",
        include_paraphrases: bool = True,
        random_state: int = 42,
        default_strategy: str = "weighted_sum",
        fit_on_init: bool = True,
    ) -> None:
        if model_type not in ("ridge", "mlp"):
            raise ValueError(f"model_type must be 'ridge' or 'mlp', got {model_type!r}")
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(embedder_model)
        self.train_tasks: Sequence[CloudIaaSTask] = (
            train_tasks if train_tasks is not None else CLOUD_IAAS_SPLITS["train"]
        )
        self.attribute_cols: Tuple[str, ...] = tuple(attribute_cols)
        self.model_type = model_type
        self.alpha = float(alpha)
        self.include_paraphrases = include_paraphrases
        self.random_state = int(random_state)
        self.default_strategy = default_strategy
        self._estimator: Any = None
        self._train_vecs: Optional[np.ndarray] = None
        self.last_overhead_seconds: float = 0.0
        if fit_on_init:
            self.fit(self.train_tasks)

    def warmup(self) -> None:
        if hasattr(self.embedder, "warmup"):
            self.embedder.warmup()
        if self._estimator is None:
            self.fit(self.train_tasks)

    def fit(self, tasks: Optional[Sequence[CloudIaaSTask]] = None) -> SupervisedWeightRegressor:
        src_tasks = tasks if tasks is not None else self.train_tasks
        if not src_tasks:
            raise ValueError("train_tasks must be non-empty")
        texts: List[str] = []
        targets: List[List[float]] = []
        for task in src_tasks:
            vec = [float(task.weights.get(c, 0.0)) for c in self.attribute_cols]
            texts.append(task.description)
            targets.append(vec)
            if self.include_paraphrases:
                for p in getattr(task, "paraphrases", ()) or ():
                    texts.append(p)
                    targets.append(vec)

        X = np.vstack([_l2_normalize(self.embedder.embed(t)) for t in texts])
        Y = np.asarray(targets, dtype=np.float64)
        if self.model_type == "ridge":
            est = Ridge(alpha=self.alpha, random_state=self.random_state)
        else:
            est = MLPRegressor(
                hidden_layer_sizes=(64,),
                max_iter=500,
                random_state=self.random_state,
            )
        est.fit(X, Y)
        self._estimator = est
        self._train_vecs = X
        return self

    def predict(self, query: str) -> Tuple[Dict[str, float], float]:
        if self._estimator is None or self._train_vecs is None:
            self.fit(self.train_tasks)
        q_vec = _l2_normalize(self.embedder.embed(query))
        raw_pred = self._estimator.predict(q_vec.reshape(1, -1))[0]
        weights = _project_simplex(raw_pred, self.attribute_cols)
        sims = self._train_vecs @ q_vec
        conf = float(np.clip(float(np.max(sims)), 0.0, 1.0)) if sims.size > 0 else 0.0
        return weights, conf

    def predict_intent(
        self,
        task_description: str,
        attribute_cols: Sequence[str],
        tool_menu: Sequence[str],
    ) -> System1Proposal:
        weights, conf = self.predict(task_description)
        aligned = {c: weights.get(c, 0.0) for c in attribute_cols}
        total = sum(aligned.values())
        if total > 0.0:
            aligned = {c: v / total for c, v in aligned.items()}
        else:
            n = len(attribute_cols)
            aligned = {c: 1.0 / n for c in attribute_cols} if n > 0 else {}
        strategy = (
            self.default_strategy
            if self.default_strategy in tool_menu
            else (tool_menu[0] if tool_menu else "weighted_sum")
        )
        return System1Proposal(
            weights=aligned,
            strategy=strategy,
            confidence=conf,
            per_query_confidences={"max_sim": conf},
        )


@dataclass
class NonDecoupledCascadeResult:
    weights: Dict[str, float]
    strategy: str
    tier: str
    escalated: bool
    confidence: float
    fallback_triggered: bool
    fallback_reason: Optional[str]
    latency_seconds: float
    small_prompt_tokens: int
    small_completion_tokens: int
    large_prompt_tokens: int
    large_completion_tokens: int
    prompt_tokens: int
    completion_tokens: int
    ranking: List[str]
    justification: str


class NonDecoupledLLMCascade:
    """Standard small -> large LLM cascade with identical 6-check validation and retry budget."""

    def __init__(
        self,
        small_backend: LLMBackend,
        large_backend: LLMBackend,
        attribute_cols: Sequence[str] = CLOUD_IAAS_ATTRIBUTE_COLUMNS,
        tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
        confidence_threshold: float = 0.70,
        max_parse_retries: int = 1,
        degenerate_threshold: Optional[float] = None,
        small_model_name: str = "small",
        large_model_name: str = "large",
        temperature: float = 0.0,
        use_cache: bool = True,
        cache_path: Optional[Path | str] = None,
    ) -> None:
        self.small_backend = small_backend
        self.large_backend = large_backend
        self.attribute_cols: Tuple[str, ...] = tuple(attribute_cols)
        self.tool_menu: Tuple[str, ...] = tuple(tool_menu)
        self.confidence_threshold = float(confidence_threshold)
        self.max_parse_retries = max(0, int(max_parse_retries))
        self.degenerate_threshold = degenerate_threshold
        self.small_model_name = str(small_model_name)
        self.large_model_name = str(large_model_name)
        self.temperature = float(temperature)
        self.use_cache = bool(use_cache)
        self.cache_path: Optional[Path] = Path(cache_path) if cache_path is not None else None
        self._cache: Dict[Tuple[str, str, str, float], NonDecoupledCascadeResult] = {}
        if self.use_cache and self.cache_path is not None and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                k = (rec["small_model"], rec["large_model"], rec["task_description"], float(rec["temperature"]))
                self._cache[k] = NonDecoupledCascadeResult(
                    weights=dict(rec["weights"]),
                    strategy=str(rec["strategy"]),
                    tier=str(rec["tier"]),
                    escalated=bool(rec["escalated"]),
                    confidence=float(rec["confidence"]),
                    fallback_triggered=bool(rec["fallback_triggered"]),
                    fallback_reason=rec.get("fallback_reason"),
                    latency_seconds=float(rec["latency_seconds"]),
                    small_prompt_tokens=int(rec["small_prompt_tokens"]),
                    small_completion_tokens=int(rec["small_completion_tokens"]),
                    large_prompt_tokens=int(rec["large_prompt_tokens"]),
                    large_completion_tokens=int(rec["large_completion_tokens"]),
                    prompt_tokens=int(rec["prompt_tokens"]),
                    completion_tokens=int(rec["completion_tokens"]),
                    ranking=pd.Series(dtype=float),
                    justification=str(rec.get("justification", "")),
                )

    def _build_schema(self) -> Dict[str, Any]:
        weight_props = {c: {"type": "number"} for c in self.attribute_cols}
        return {
            "type": "object",
            "properties": {
                "weights": {
                    "type": "object",
                    "properties": weight_props,
                    "required": list(self.attribute_cols),
                    "additionalProperties": False,
                },
                "strategy": {"type": "string"},
                "justification": {"type": "string"},
                "confidence": {"type": "number"},
            },
            "required": ["weights", "strategy", "justification"],
        }

    def _call_stage(
        self,
        backend: LLMBackend,
        task_description: str,
        perception: PoolPerception,
    ) -> Tuple[ValidationResult, float, int, int, float]:
        system_prompt, user_prompt = build_prompt(
            task_description,
            perception,
            self.attribute_cols,
            memory_digest="",
            tool_menu=self.tool_menu,
        )
        system_prompt = (
            f"{system_prompt}\nAlso include a numeric \"confidence\" in [0.0, 1.0] "
            "reflecting your certainty in the weight vector."
        )
        json_schema = self._build_schema()
        total_in = 0
        total_out = 0
        total_overhead_s = 0.0
        last_val: Optional[ValidationResult] = None

        for _ in range(1 + self.max_parse_retries):
            raw_text, usage = backend.complete(system_prompt, user_prompt, json_schema=json_schema)
            total_overhead_s += float(getattr(backend, "last_overhead_seconds", 0.0))
            total_in += int(usage.get("prompt_tokens", 0))
            total_out += int(usage.get("completion_tokens", 0))
            try:
                parsed: Optional[dict] = parse_llm_json(raw_text)
            except LLMOutputParseError:
                parsed = None
            val = validate_agent_output(
                parsed,
                task_description,
                self.attribute_cols,
                self.tool_menu,
                degenerate_threshold=self.degenerate_threshold,
            )
            last_val = val
            if not val.fallback_triggered and parsed is not None:
                raw_conf = parsed.get("confidence", 1.0)
                try:
                    conf_f = float(raw_conf)
                    if not math.isfinite(conf_f):
                        conf_f = 0.0
                except (TypeError, ValueError):
                    conf_f = 0.0
                conf = float(np.clip(conf_f, 0.0, 1.0))
                return val, conf, total_in, total_out, total_overhead_s

        assert last_val is not None
        return last_val, 0.0, total_in, total_out, total_overhead_s

    def decide(
        self,
        task_description: str,
        candidate_pool: CandidatePool,
        strategy_override: Optional[str] = None,
    ) -> NonDecoupledCascadeResult:
        cache_key = (self.small_model_name, self.large_model_name, task_description, self.temperature)
        if self.use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            effective_strategy = strategy_override or cached.strategy
            ranking = score_pool(candidate_pool, cached.weights, effective_strategy)
            return NonDecoupledCascadeResult(
                weights=dict(cached.weights),
                strategy=effective_strategy,
                tier=cached.tier,
                escalated=cached.escalated,
                confidence=cached.confidence,
                fallback_triggered=cached.fallback_triggered,
                fallback_reason=cached.fallback_reason,
                latency_seconds=cached.latency_seconds,
                small_prompt_tokens=cached.small_prompt_tokens,
                small_completion_tokens=cached.small_completion_tokens,
                large_prompt_tokens=cached.large_prompt_tokens,
                large_completion_tokens=cached.large_completion_tokens,
                prompt_tokens=cached.prompt_tokens,
                completion_tokens=cached.completion_tokens,
                ranking=ranking,
                justification=cached.justification,
            )

        t0 = time.perf_counter()
        perception = summarize_pool(candidate_pool)

        small_val, small_conf, s_in, s_out, s_overhead = self._call_stage(
            self.small_backend, task_description, perception
        )
        if not small_val.fallback_triggered and small_conf >= self.confidence_threshold:
            final_val = small_val
            final_conf = small_conf
            tier = "small_llm"
            escalated = False
            l_in = 0
            l_out = 0
            l_overhead = 0.0
        else:
            large_val, large_conf, l_in, l_out, l_overhead = self._call_stage(
                self.large_backend, task_description, perception
            )
            final_val = large_val
            final_conf = large_conf
            tier = "large_llm"
            escalated = True

        effective_strategy = strategy_override or final_val.strategy
        ranking = score_pool(candidate_pool, final_val.weights, effective_strategy)
        latency_s = max(0.0, (time.perf_counter() - t0) - (s_overhead + l_overhead))

        result = NonDecoupledCascadeResult(
            weights=final_val.weights,
            strategy=effective_strategy,
            tier=tier,
            escalated=escalated,
            confidence=final_conf,
            fallback_triggered=final_val.fallback_triggered,
            fallback_reason=final_val.fallback_reason,
            latency_seconds=latency_s,
            small_prompt_tokens=s_in,
            small_completion_tokens=s_out,
            large_prompt_tokens=l_in,
            large_completion_tokens=l_out,
            prompt_tokens=s_in + l_in,
            completion_tokens=s_out + l_out,
            ranking=ranking,
            justification=final_val.justification,
        )
        if self.use_cache:
            self._cache[cache_key] = result
            if self.cache_path is not None:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                rec = {
                    "small_model": self.small_model_name,
                    "large_model": self.large_model_name,
                    "task_description": task_description,
                    "temperature": self.temperature,
                    "weights": result.weights,
                    "strategy": result.strategy,
                    "tier": result.tier,
                    "escalated": result.escalated,
                    "confidence": result.confidence,
                    "fallback_triggered": result.fallback_triggered,
                    "fallback_reason": result.fallback_reason,
                    "latency_seconds": result.latency_seconds,
                    "small_prompt_tokens": result.small_prompt_tokens,
                    "small_completion_tokens": result.small_completion_tokens,
                    "large_prompt_tokens": result.large_prompt_tokens,
                    "large_completion_tokens": result.large_completion_tokens,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "justification": result.justification,
                }
                with self.cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
        return result
