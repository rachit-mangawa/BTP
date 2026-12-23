from __future__ import annotations

import os
from typing import Any, Dict, List, Literal, Optional, Sequence

from scripts.config import AppConfig
from scripts.tiers.rate_limit import RateLimiter, execute_with_rate_limit
from scripts.tiers.tier1_laya import ATTRIBUTE_DESCRIPTIONS, STRATEGY_CRITERIA, LayaDecisionModel
from scripts.types import System1Model, System1Proposal

DEFAULT_SCORE_CRITERIA: List[str] = [
    "0 - negligible importance",
    "1 - low importance",
    "2 - moderate importance",
    "3 - high importance",
    "4 - critical priority",
]

DEFAULT_QOS_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "high_throughput_streaming": {
        "description": "Real-time video/audio streaming or live feeds prioritizing sustained throughput and low latency over rare silent retries.",
        "weights": {"response_time": 0.20, "availability": 0.05, "throughput": 0.32, "successability": 0.05, "reliability": 0.05, "compliance": 0.03, "best_practices": 0.03, "latency": 0.25, "documentation": 0.02},
    },
    "mission_critical_financial": {
        "description": "Banking, payments, or payroll backends where availability and fault-free reliability are non-negotiable over speed.",
        "weights": {"response_time": 0.05, "availability": 0.30, "throughput": 0.05, "successability": 0.14, "reliability": 0.32, "compliance": 0.06, "best_practices": 0.03, "latency": 0.03, "documentation": 0.02},
    },
    "batch_compute": {
        "description": "Unattended overnight batch analytics or bulk catalog indexing needing high throughput and completion successability.",
        "weights": {"response_time": 0.03, "availability": 0.08, "throughput": 0.35, "successability": 0.30, "reliability": 0.14, "compliance": 0.03, "best_practices": 0.03, "latency": 0.02, "documentation": 0.02},
    },
    "low_cost_prototype": {
        "description": "Early-stage hobby, student, or hackathon prototypes needing clear documentation and easy best-practices integration.",
        "weights": {"response_time": 0.05, "availability": 0.05, "throughput": 0.05, "successability": 0.06, "reliability": 0.05, "compliance": 0.04, "best_practices": 0.28, "latency": 0.04, "documentation": 0.38},
    },
    "iot_reliable_edge": {
        "description": "High-frequency IoT sensor telemetry requiring fast per-call response time and high request successability.",
        "weights": {"response_time": 0.34, "availability": 0.12, "throughput": 0.08, "successability": 0.26, "reliability": 0.10, "compliance": 0.02, "best_practices": 0.02, "latency": 0.04, "documentation": 0.02},
    },
    "compliance_enterprise": {
        "description": "Audit-regulated enterprise backends prioritizing industry standards compliance and engineering best practices.",
        "weights": {"response_time": 0.03, "availability": 0.10, "throughput": 0.03, "successability": 0.06, "reliability": 0.10, "compliance": 0.36, "best_practices": 0.26, "latency": 0.03, "documentation": 0.03},
    },
    "balanced_general": {
        "description": "General-purpose or hybrid workloads balancing reliability, speed, throughput, and conformance.",
        "weights": {"response_time": 0.15, "availability": 0.15, "throughput": 0.15, "successability": 0.13, "reliability": 0.15, "compliance": 0.08, "best_practices": 0.07, "latency": 0.08, "documentation": 0.04},
    },
}


def _build_score_criteria(score_levels: int) -> List[str]:
    if score_levels < 2 or score_levels > 255:
        raise ValueError(f"score_levels must be in [2, 255], got {score_levels}")
    if score_levels == 5:
        return list(DEFAULT_SCORE_CRITERIA)
    return [f"{i} - importance level {i} of {score_levels - 1}" for i in range(score_levels)]


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _normalize_weights(raw_weights: Dict[str, float], attribute_cols: Sequence[str]) -> Dict[str, float]:
    total = sum(raw_weights.values())
    if total > 0.0:
        return {k: v / total for k, v in raw_weights.items()}
    n = len(attribute_cols)
    return {k: 1.0 / n for k in attribute_cols} if n > 0 else {}


class GeminiDecisionModel:
    def __init__(
        self,
        model_id: str = "gemini-decision-1",
        api_version: str = "v1beta",
        api_key_env: str = "GEMINI_API_KEY",
        mode: Literal["choice", "score"] = "choice",
        score_levels: int = 5,
        confidence_agg: Literal["min", "mean"] = "mean",
        qos_archetypes: Optional[Dict[str, Dict[str, Any]]] = None,
        api_key: Optional[str] = None,
        rate_limiter: Optional[RateLimiter] = None,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 60.0,
    ) -> None:
        if confidence_agg not in ("min", "mean"):
            raise ValueError(f"confidence_agg must be 'min' or 'mean', got {confidence_agg!r}")
        if mode not in ("choice", "score"):
            raise ValueError(f"mode must be 'choice' or 'score', got {mode!r}")
        if score_levels < 2 or score_levels > 255:
            raise ValueError(f"score_levels must be in [2, 255], got {score_levels}")
        self.model_id = model_id
        self.api_version = api_version
        self.api_key_env = api_key_env
        self.mode = mode
        self.score_levels = score_levels
        self.confidence_agg = confidence_agg
        self.qos_archetypes = qos_archetypes if qos_archetypes else DEFAULT_QOS_ARCHETYPES
        self.api_key = api_key
        self.rate_limiter = rate_limiter
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self._client: Any = None
        self.last_overhead_seconds: float = 0.0
        self.last_retry_count: int = 0
        self.last_archetype: Optional[str] = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            key = self.api_key or os.environ.get(self.api_key_env)
            if not key:
                raise ValueError(f"No Gemini API key found. Set {self.api_key_env}.")
            self._client = genai.Client(api_key=key, http_options={"api_version": self.api_version})
        return self._client

    def warmup(self) -> None:
        self._get_client()

    @staticmethod
    def _extract_confidence(ans: Any) -> float:
        conf = _get_field(ans, "confidence")
        if conf is not None:
            return float(conf)
        probs = _get_field(ans, "probabilities")
        if isinstance(probs, dict) and probs:
            return float(max(probs.values()))
        if isinstance(probs, (list, tuple)) and probs:
            return float(max(probs))
        return 1.0

    def _aggregate_confidence(self, per_query_conf: Dict[str, float]) -> float:
        confs = list(per_query_conf.values())
        if not confs:
            return 0.0
        if self.confidence_agg == "min":
            return float(min(confs))
        return float(sum(confs) / len(confs))

    def _predict_choice(
        self,
        task_description: str,
        attribute_cols: Sequence[str],
        tool_menu: Sequence[str],
    ) -> System1Proposal:
        archetypes = self.qos_archetypes
        questions: Dict[str, Dict[str, Any]] = {
            "qos_archetype": {
                "type": "choice",
                "instructions": "Select the QoS priority archetype that best matches this workload.",
                "criteria": {k: str(v.get("description", k)) for k, v in archetypes.items()},
            },
            "mcdm_strategy": {
                "type": "choice",
                "instructions": "Select the best deterministic MCDM ranking strategy.",
                "criteria": {s: STRATEGY_CRITERIA.get(s, s) for s in tool_menu},
            },
        }
        client = self._get_client()
        resp, _, overhead_s, retry_count = execute_with_rate_limit(
            lambda: client.decisions.create(
                model=self.model_id,
                input=task_description,
                questions=questions,
            ),
            rate_limiter=self.rate_limiter,
            max_retries=self.max_retries,
            backoff_base_s=self.backoff_base_s,
            backoff_max_s=self.backoff_max_s,
        )
        self.last_overhead_seconds = overhead_s
        self.last_retry_count = retry_count

        answers = _get_field(resp, "answers") or {}
        arch_ans = answers.get("qos_archetype", {})
        chosen_arch = str(_get_field(arch_ans, "choice", "") or "")
        self.last_archetype = chosen_arch or None
        probs = _get_field(arch_ans, "probabilities")
        raw_weights: Dict[str, float] = {c: 0.0 for c in attribute_cols}

        if isinstance(probs, dict) and any(k in archetypes for k in probs):
            for k, p in probs.items():
                if k in archetypes:
                    pk = max(0.0, float(p))
                    w_map = archetypes[k].get("weights", {})
                    for col in attribute_cols:
                        raw_weights[col] += pk * float(w_map.get(col, 0.0))
        elif chosen_arch in archetypes:
            w_map = archetypes[chosen_arch].get("weights", {})
            for col in attribute_cols:
                raw_weights[col] = max(0.0, float(w_map.get(col, 0.0)))

        weights = _normalize_weights(raw_weights, attribute_cols)
        strat_ans = answers.get("mcdm_strategy", {})
        default_strat = tool_menu[0] if tool_menu else "topsis"
        strategy = str(_get_field(strat_ans, "choice", default_strat) or default_strat)

        per_query_conf = {
            "qos_archetype": self._extract_confidence(arch_ans),
            "mcdm_strategy": self._extract_confidence(strat_ans),
        }
        return System1Proposal(
            weights=weights,
            strategy=strategy,
            confidence=self._aggregate_confidence(per_query_conf),
            per_query_confidences=per_query_conf,
        )

    def _predict_score(
        self,
        task_description: str,
        attribute_cols: Sequence[str],
        tool_menu: Sequence[str],
    ) -> System1Proposal:
        score_criteria = _build_score_criteria(self.score_levels)
        questions: Dict[str, Dict[str, Any]] = {}
        for col in attribute_cols:
            desc = ATTRIBUTE_DESCRIPTIONS.get(col, col.replace("_", " "))
            questions[f"weight_{col}"] = {
                "type": "score",
                "instructions": f"Rate how important {col} ({desc}) is for this task.",
                "criteria": score_criteria,
            }
        questions["strategy"] = {
            "type": "choice",
            "instructions": "Select the best deterministic MCDM ranking strategy.",
            "criteria": {s: STRATEGY_CRITERIA.get(s, s) for s in tool_menu},
        }

        client = self._get_client()
        resp, _, overhead_s, retry_count = execute_with_rate_limit(
            lambda: client.decisions.create(
                model=self.model_id,
                input=task_description,
                questions=questions,
            ),
            rate_limiter=self.rate_limiter,
            max_retries=self.max_retries,
            backoff_base_s=self.backoff_base_s,
            backoff_max_s=self.backoff_max_s,
        )
        self.last_overhead_seconds = overhead_s
        self.last_retry_count = retry_count
        self.last_archetype = None

        answers = _get_field(resp, "answers") or {}
        raw_weights: Dict[str, float] = {}
        per_query_conf: Dict[str, float] = {}
        for col in attribute_cols:
            q_key = f"weight_{col}"
            ans = answers.get(q_key, {})
            raw_weights[col] = max(0.0, float(_get_field(ans, "score", 0.0) or 0.0))
            per_query_conf[q_key] = self._extract_confidence(ans)

        weights = _normalize_weights(raw_weights, attribute_cols)
        strat_ans = answers.get("strategy", {})
        default_strat = tool_menu[0] if tool_menu else "topsis"
        strategy = str(_get_field(strat_ans, "choice", default_strat) or default_strat)
        per_query_conf["strategy"] = self._extract_confidence(strat_ans)

        return System1Proposal(
            weights=weights,
            strategy=strategy,
            confidence=self._aggregate_confidence(per_query_conf),
            per_query_confidences=per_query_conf,
        )

    def predict_intent(
        self,
        task_description: str,
        attribute_cols: Sequence[str],
        tool_menu: Sequence[str],
    ) -> System1Proposal:
        if self.mode == "choice":
            return self._predict_choice(task_description, attribute_cols, tool_menu)
        return self._predict_score(task_description, attribute_cols, tool_menu)


class OpenAIDecisionModel:
    """Tier 1 decision classifier backed by any OpenAI-compatible provider (e.g. nvidia_nim, groq, gemini, ollama)."""

    def __init__(
        self,
        provider: str = "nvidia_nim",
        model_id: str = "nvidia/nemotron-3.5-decision-8b",
        base_url: Optional[str] = "https://integrate.api.nvidia.com/v1",
        api_key_env: str = "NVIDIA_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 60.0,
        confidence_agg: Literal["min", "mean"] = "mean",
        qos_archetypes: Optional[Dict[str, Dict[str, Any]]] = None,
        rate_limiter: Optional[RateLimiter] = None,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 60.0,
    ) -> None:
        self.provider = provider
        self.model_id = model_id
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.mode = "choice"
        self.confidence_agg = confidence_agg
        self.qos_archetypes = qos_archetypes if qos_archetypes else DEFAULT_QOS_ARCHETYPES
        self.rate_limiter = rate_limiter
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self._backend: Any = None
        self.last_overhead_seconds: float = 0.0
        self.last_retry_count: int = 0
        self.last_archetype: Optional[str] = None

    def _get_backend(self) -> Any:
        if self._backend is None:
            from scripts.tiers.backends import build_backend_from_config

            self._backend = build_backend_from_config(
                {
                    "provider": self.provider,
                    "model": self.model_id,
                    "base_url": self.base_url,
                    "api_key_env": self.api_key_env,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "timeout_s": self.timeout_s,
                },
                rate_limit={
                    "tier2_min_interval_s": self.rate_limiter.min_interval_s if self.rate_limiter else 0.35,
                    "max_retries": self.max_retries,
                    "backoff_base_s": self.backoff_base_s,
                    "backoff_max_s": self.backoff_max_s,
                },
            )
        return self._backend

    def warmup(self) -> None:
        self._get_backend()

    def predict_intent(
        self,
        task_description: str,
        attribute_cols: Sequence[str],
        tool_menu: Sequence[str],
    ) -> System1Proposal:
        import json as _json

        archetypes = self.qos_archetypes
        arch_list = "\n".join(f"- {k}: {v.get('description', k)}" for k, v in archetypes.items())
        strat_list = ", ".join(tool_menu) if tool_menu else "weighted_sum, topsis, skyline_then_topsis"
        sys_prompt = (
            "You are a Tier 1 QoS workload classifier. Return ONLY a JSON object with keys: "
            "qos_archetype (one of the listed archetypes), mcdm_strategy (one of the listed strategies), "
            "and confidence (float in [0.0, 1.0] indicating certainty that a single archetype fits)."
        )
        user_prompt = (
            f"Workload: {task_description}\n\n"
            f"Archetypes:\n{arch_list}\n\n"
            f"Strategies: {strat_list}"
        )
        backend = self._get_backend()
        raw_text, _ = backend.complete(sys_prompt, user_prompt)
        self.last_overhead_seconds = getattr(backend, "last_overhead_seconds", 0.0)
        self.last_retry_count = getattr(backend, "last_retry_count", 0)

        default_arch = next(iter(archetypes.keys()), "balanced_general")
        default_strat = tool_menu[0] if tool_menu else "topsis"
        chosen_arch = default_arch
        strategy = default_strat
        conf = 0.5
        try:
            start = raw_text.find("{")
            end = raw_text.rfind("}")
            parsed = _json.loads(raw_text[start : end + 1] if start != -1 and end != -1 else raw_text)
            if isinstance(parsed, dict):
                cand_arch = str(parsed.get("qos_archetype", "")).strip()
                if cand_arch in archetypes:
                    chosen_arch = cand_arch
                cand_strat = str(parsed.get("mcdm_strategy", "")).strip()
                if not tool_menu or cand_strat in tool_menu:
                    strategy = cand_strat or default_strat
                conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
        except Exception:
            pass

        self.last_archetype = chosen_arch
        w_map = archetypes.get(chosen_arch, {}).get("weights", {})
        raw_weights = {col: max(0.0, float(w_map.get(col, 0.0))) for col in attribute_cols}
        weights = _normalize_weights(raw_weights, attribute_cols)
        per_query_conf = {"qos_archetype": conf, "mcdm_strategy": conf}
        return System1Proposal(
            weights=weights,
            strategy=strategy,
            confidence=conf,
            per_query_confidences=per_query_conf,
        )


def build_system1_from_config(
    cfg: AppConfig,
    confidence_agg: Optional[Literal["min", "mean"]] = None,
    tier1_backend: Optional[str] = None,
) -> System1Model:
    backend = (tier1_backend or cfg.cascade.tier1_backend).lower()
    agg: Literal["min", "mean"] = confidence_agg or cfg.cascade.confidence_agg  # type: ignore[assignment]
    if backend == "laya":
        return LayaDecisionModel(model_id=cfg.cascade.laya_model_id, confidence_agg=agg)
    if backend in ("openai_compat", "nvidia_nim", "groq", "openai", "ollama"):
        rl = RateLimiter(cfg.rate_limit.tier1_min_interval_s)
        prov = cfg.cascade.tier1_provider if backend == "openai_compat" else backend
        return OpenAIDecisionModel(
            provider=prov,
            model_id=cfg.cascade.tier1_model,
            base_url=cfg.cascade.tier1_base_url,
            api_key_env=cfg.cascade.tier1_api_key_env,
            temperature=cfg.cascade.tier1_temperature,
            max_tokens=cfg.cascade.tier1_max_tokens,
            timeout_s=cfg.cascade.tier1_timeout_s,
            confidence_agg=agg,
            qos_archetypes=cfg.cascade.qos_archetypes or None,
            rate_limiter=rl,
            max_retries=cfg.rate_limit.max_retries,
            backoff_base_s=cfg.rate_limit.backoff_base_s,
            backoff_max_s=cfg.rate_limit.backoff_max_s,
        )
    if backend == "gemini_decision":
        rl = RateLimiter(cfg.rate_limit.tier1_min_interval_s)
        mode: Literal["choice", "score"] = cfg.cascade.gemini_decision_mode  # type: ignore[assignment]
        return GeminiDecisionModel(
            model_id=cfg.cascade.gemini_decision_model,
            api_version=cfg.cascade.gemini_decision_api_version,
            api_key_env=cfg.cascade.gemini_decision_api_key_env,
            mode=mode,
            score_levels=cfg.cascade.gemini_decision_score_levels,
            confidence_agg=agg,
            qos_archetypes=cfg.cascade.qos_archetypes or None,
            rate_limiter=rl,
            max_retries=cfg.rate_limit.max_retries,
            backoff_base_s=cfg.rate_limit.backoff_base_s,
            backoff_max_s=cfg.rate_limit.backoff_max_s,
        )
    if backend in ("local_embed", "local_embed_nearest", "local_embed_softmax"):
        from scripts.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES, LocalEmbeddingTier1

        archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or cfg.cascade.qos_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
        embed_mode: Literal["nearest", "softmax_mix"] = "softmax_mix" if backend == "local_embed_softmax" else "nearest"
        return LocalEmbeddingTier1(
            archetypes=archetypes,
            mode=embed_mode,
            embedder_model=cfg.cascade.embedder_model,
        )
    raise ValueError(f"unknown tier1_backend: {backend!r}")
