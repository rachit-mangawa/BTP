"""3-Tier Cascade Controller: Tier 0 (SemanticIndex) -> Tier 1 (Laya) -> Tier 2 (LLM) -> Step 4 (MCDM)."""
from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Dict, Optional

import numpy as np

from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.tier0_index import SemanticIndex
from cascade_qos.tiers.memory import new_record_id
from cascade_qos.tiers.reasoners import AgentController
from cascade_qos.tiers.validation import validate_agent_output
from cascade_qos.types import CandidatePool, CascadeDecision, PoolPerception, System1Model

if TYPE_CHECKING:
    from cascade_qos.tiers.tier1_cache import Tier1DecisionCache
    from cascade_qos.tiers.tier2_cache import Tier2LLMCache


def compute_pool_perception(pool: CandidatePool) -> PoolPerception:
    """Compute lightweight PoolPerception (outlier_fraction, conflict_score, variance, missing_fraction)."""
    attrs = list(pool.attribute_cols)
    n = len(pool.df)
    m = len(attrs)
    if n == 0 or m == 0:
        return PoolPerception(
            n_candidates=n,
            attribute_cols=attrs,
            variance={c: 0.0 for c in attrs},
            pairwise_correlation={},
            conflict_score=0.0,
            outlier_fraction=0.0,
            missing_fraction=0.0,
        )

    X = pool.to_numpy()
    variance = {}
    for idx, c in enumerate(attrs):
        col = X[:, idx]
        valid_vals = col[~np.isnan(col)]
        variance[c] = float(np.var(valid_vals)) if len(valid_vals) > 0 else 0.0

    outlier_fraction = 0.0
    if n >= 4:
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        valid_cols = (~np.isnan(iqr)) & (iqr > 1e-12)
        if np.any(valid_cols):
            lo = q1[valid_cols] - 1.5 * iqr[valid_cols]
            hi = q3[valid_cols] + 1.5 * iqr[valid_cols]
            sub_v = X[:, valid_cols]
            outlier_fraction = float(np.any((sub_v < lo) | (sub_v > hi), axis=1).mean())

    conflict_score = 0.0
    if n >= 2 and m >= 2:
        stds = np.nanstd(X, axis=0)
        std_valid = (~np.isnan(stds)) & (stds > 1e-12)
        if int(np.sum(std_valid)) >= 2:
            sub_c = X[:, std_valid]
            if not np.isnan(sub_c).any():
                corr = np.corrcoef(sub_c, rowvar=False)
                iu = np.triu_indices(corr.shape[0], k=1)
                vals = corr[iu]
                neg = vals[np.isfinite(vals) & (vals < 0.0)]
                if len(neg) > 0:
                    conflict_score = float(np.mean(-neg))

    missing_fraction = float(np.isnan(X).mean())
    return PoolPerception(
        n_candidates=n,
        attribute_cols=attrs,
        variance=variance,
        pairwise_correlation={},
        conflict_score=conflict_score,
        outlier_fraction=outlier_fraction,
        missing_fraction=missing_fraction,
    )


def select_mcdm_strategy(
    proposed_strategy: str,
    perception: PoolPerception,
    outlier_threshold: float = 0.15,
    conflict_threshold: float = 0.35,
) -> str:
    """Route outlier-heavy pools to topsis or skyline_then_topsis unless already robust."""
    if perception.outlier_fraction >= outlier_threshold:
        if perception.conflict_score >= conflict_threshold or proposed_strategy == "skyline_then_topsis":
            return "skyline_then_topsis"
        return "topsis"
    return proposed_strategy


class CascadeController:
    def __init__(
        self,
        agent_controller: AgentController,
        semantic_index: SemanticIndex,
        system1_model: System1Model,
        similarity_threshold: float = 0.85,
        confidence_threshold: float = 0.70,
        write_back_tier1: bool = True,
        write_back_confidence_threshold: Optional[float] = None,
        allow_tier2_write_back: bool = True,
    ) -> None:
        self.agent_controller = agent_controller
        self.semantic_index = semantic_index
        self.system1_model = system1_model
        self.similarity_threshold = similarity_threshold
        self.confidence_threshold = confidence_threshold
        self.write_back_tier1 = write_back_tier1
        self.write_back_confidence_threshold = (
            confidence_threshold
            if write_back_confidence_threshold is None
            else write_back_confidence_threshold
        )
        self.allow_tier2_write_back = allow_tier2_write_back
        self._tier2_lock = threading.Lock()

    def warmup(self, sample_pool: Optional[CandidatePool] = None) -> None:
        if hasattr(self.semantic_index.embedder, "warmup"):
            self.semantic_index.embedder.warmup()
        else:
            self.semantic_index.embedder.embed("warmup")
        if hasattr(self.system1_model, "warmup"):
            self.system1_model.warmup()
        if sample_pool is not None:
            attrs = self.agent_controller.attribute_cols
            score_pool(sample_pool, {c: 1.0 / len(attrs) for c in attrs}, "skyline_then_topsis")

    @staticmethod
    def _empty_perception(candidate_pool: CandidatePool) -> PoolPerception:
        attrs = list(candidate_pool.attribute_cols)
        return PoolPerception(
            n_candidates=len(candidate_pool.df),
            attribute_cols=attrs,
            variance={c: 0.0 for c in attrs},
            pairwise_correlation={},
            conflict_score=0.0,
            outlier_fraction=0.0,
            missing_fraction=0.0,
        )

    def _try_fast_tier(
        self,
        task_description: str,
        candidate_pool: CandidatePool,
        weights: Dict[str, float],
        strategy: str,
        tier: str,
        tier1_confidence: Optional[float],
        strategy_override: Optional[str],
        t0: float,
        overhead_s: float = 0.0,
    ) -> Optional[CascadeDecision]:
        val = validate_agent_output(
            {"weights": weights, "strategy": strategy, "justification": f"{tier}_fast_tier"},
            task_description,
            list(candidate_pool.attribute_cols),
            self.agent_controller.tool_menu,
        )
        if val.fallback_triggered:
            return None
        perc = compute_pool_perception(candidate_pool)
        eff_strat = strategy_override or select_mcdm_strategy(val.strategy, perc)
        ranking = score_pool(candidate_pool, val.weights, eff_strat)
        if (
            tier == "laya"
            and self.write_back_tier1
            and tier1_confidence is not None
            and tier1_confidence >= self.write_back_confidence_threshold
        ):
            self.semantic_index.add(task_description, val.weights, strategy_override or val.strategy)
        return CascadeDecision(
            record_id=new_record_id(),
            task_description=task_description,
            perception=perc,
            weights=val.weights,
            strategy=eff_strat,
            justification=val.justification,
            fallback_triggered=False,
            fallback_reason=None,
            ranking=ranking,
            latency_seconds=max(0.0, (time.perf_counter() - t0) - overhead_s),
            api_calls=0,
            raw_llm_text=None,
            tier=tier,
            tier1_confidence=tier1_confidence,
        )

    def decide(
        self,
        task_description: str,
        candidate_pool: CandidatePool,
        strategy_override: Optional[str] = None,
        use_memory: bool = True,
    ) -> CascadeDecision:
        t0 = time.perf_counter()
        attrs = list(candidate_pool.attribute_cols)
        tool_menu = self.agent_controller.tool_menu

        hit = self.semantic_index.query(
            task_description,
            similarity_threshold=self.similarity_threshold,
            expected_attributes=attrs,
        )
        if hit is not None:
            dec = self._try_fast_tier(
                task_description, candidate_pool, hit.weights, hit.strategy, "index", None, strategy_override, t0
            )
            if dec is not None:
                return dec

        t_t0_end = time.perf_counter()
        prop = self.system1_model.predict_intent(task_description, attrs, tool_menu)
        t1_overhead = float(getattr(self.system1_model, "last_overhead_seconds", 0.0))
        t_t1_end = time.perf_counter()
        t0_elapsed = t_t0_end - t0
        t1_elapsed = max(0.0, (t_t1_end - t_t0_end) - t1_overhead)
        if prop.confidence >= self.confidence_threshold:
            dec = self._try_fast_tier(
                task_description,
                candidate_pool,
                prop.weights,
                prop.strategy,
                "laya",
                prop.confidence,
                strategy_override,
                t0,
                overhead_s=t1_overhead,
            )
            if dec is not None:
                dec.routing_overhead_seconds = t0_elapsed
                return dec

        with self._tier2_lock:
            llm_dec = self.agent_controller.decide(
                task_description,
                candidate_pool,
                strategy_override=strategy_override,
                use_memory=use_memory,
                use_cache=False,
            )
        t2_overhead = (
            float(getattr(self.agent_controller.backend, "last_overhead_seconds", 0.0))
            if llm_dec.api_calls > 0
            else 0.0
        )

        if self.allow_tier2_write_back and not llm_dec.fallback_triggered:
            self.semantic_index.add(task_description, llm_dec.weights, llm_dec.strategy)

        return CascadeDecision(
            record_id=llm_dec.record_id,
            task_description=task_description,
            perception=llm_dec.perception,
            weights=llm_dec.weights,
            strategy=llm_dec.strategy,
            justification=llm_dec.justification,
            fallback_triggered=llm_dec.fallback_triggered,
            fallback_reason=llm_dec.fallback_reason,
            ranking=llm_dec.ranking,
            latency_seconds=max(0.0, (time.perf_counter() - t0) - (t1_overhead + t2_overhead)),
            api_calls=llm_dec.api_calls,
            raw_llm_text=llm_dec.raw_llm_text,
            prompt_tokens=llm_dec.prompt_tokens,
            completion_tokens=llm_dec.completion_tokens,
            tier="llm",
            tier1_confidence=prop.confidence,
            routing_overhead_seconds=t0_elapsed + t1_elapsed,
        )

    def decide_with_caches(
        self,
        query: str,
        pool: CandidatePool,
        t1_cache: Optional[Tier1DecisionCache] = None,
        t2_cache: Optional[Tier2LLMCache] = None,
        strategy_override: Optional[str] = None,
        *,
        schema_hash_str: str = "",
        llm_provider: str = "",
        llm_model: str = "",
        reasoner_mode: str = "DirectWeightReasoner",
        llm_temperature: float = 0.0,
        tier1_label: str = "decision",
        allow_write_back: bool = True,
        use_memory: bool = False,
    ) -> CascadeDecision:
        """Route query through Tier 0 -> Tier 1 (cached or live) -> Tier 2 (cached or live) -> MCDM."""
        t0 = time.perf_counter()
        attrs = list(pool.attribute_cols)
        tool_menu = self.agent_controller.tool_menu

        if self.semantic_index is not None:
            hit = self.semantic_index.query(
                query,
                similarity_threshold=self.similarity_threshold,
                expected_attributes=attrs,
            )
            if hit is not None:
                dec = self._try_fast_tier(
                    query, pool, hit.weights, hit.strategy, "index", None, strategy_override, t0
                )
                if dec is not None:
                    return dec

        t_t0_end = time.perf_counter()
        t0_elapsed = t_t0_end - t0

        if t1_cache is not None:
            pred1 = t1_cache.predict(self.system1_model, query, attrs, tool_menu, schema_hash_str)
            p1_weights, p1_strategy, p1_conf = pred1.weights, pred1.strategy, pred1.confidence
            t1_lat_s = pred1.latency_ms / 1000.0
        else:
            prop = self.system1_model.predict_intent(query, attrs, tool_menu)
            t1_overhead = float(getattr(self.system1_model, "last_overhead_seconds", 0.0))
            t1_lat_s = max(0.0, (time.perf_counter() - t_t0_end) - t1_overhead)
            p1_weights, p1_strategy, p1_conf = prop.weights, prop.strategy, prop.confidence

        if p1_conf >= self.confidence_threshold:
            val = validate_agent_output(
                {"weights": p1_weights, "strategy": p1_strategy, "justification": f"{tier1_label}_fast_tier"},
                query,
                attrs,
                tool_menu,
            )
            if not val.fallback_triggered:
                perc = compute_pool_perception(pool)
                eff_strat = strategy_override or select_mcdm_strategy(val.strategy, perc)
                t_score0 = time.perf_counter()
                ranking = score_pool(pool, val.weights, eff_strat)
                score_elapsed = time.perf_counter() - t_score0
                if (
                    allow_write_back
                    and self.semantic_index is not None
                    and self.write_back_tier1
                    and p1_conf >= self.write_back_confidence_threshold
                ):
                    self.semantic_index.add(query, val.weights, strategy_override or val.strategy)
                return CascadeDecision(
                    record_id=new_record_id(),
                    task_description=query,
                    perception=perc,
                    weights=val.weights,
                    strategy=eff_strat,
                    justification=val.justification,
                    fallback_triggered=False,
                    fallback_reason=None,
                    ranking=ranking,
                    latency_seconds=max(0.0, t0_elapsed + t1_lat_s + score_elapsed),
                    api_calls=0,
                    raw_llm_text=None,
                    tier=tier1_label,
                    tier1_confidence=p1_conf,
                    routing_overhead_seconds=t0_elapsed,
                )

        if t2_cache is not None:
            pred2 = t2_cache.predict(
                self.agent_controller,
                query,
                pool,
                llm_provider,
                llm_model,
                reasoner_mode,
                schema_hash_str,
                llm_temperature,
                strategy_override=strategy_override,
            )
            perc = compute_pool_perception(pool)
            eff_strat = strategy_override or select_mcdm_strategy(pred2.strategy, perc)
            t_score0 = time.perf_counter()
            ranking = score_pool(pool, pred2.weights, eff_strat)
            score_elapsed = time.perf_counter() - t_score0
            t2_lat_s = pred2.latency_ms / 1000.0
            weights2 = pred2.weights
            fb2 = pred2.fallback_triggered
            fb_reason2 = "cached_fallback" if fb2 else None
            in_tok2, out_tok2 = pred2.input_tokens, pred2.output_tokens
            api_calls2 = 1
            rec_id = new_record_id()
            just = "cached_tier2"
            raw_txt = None
        else:
            with self._tier2_lock:
                llm_dec = self.agent_controller.decide(
                    query,
                    pool,
                    strategy_override=strategy_override,
                    use_memory=use_memory,
                    use_cache=False,
                )
            t2_overhead = (
                float(getattr(self.agent_controller.backend, "last_overhead_seconds", 0.0))
                if llm_dec.api_calls > 0
                else 0.0
            )
            t2_lat_s = max(0.0, llm_dec.latency_seconds - t2_overhead)
            eff_strat = llm_dec.strategy
            ranking = llm_dec.ranking
            score_elapsed = 0.0
            weights2 = llm_dec.weights
            fb2 = llm_dec.fallback_triggered
            fb_reason2 = llm_dec.fallback_reason
            in_tok2, out_tok2 = llm_dec.prompt_tokens, llm_dec.completion_tokens
            api_calls2 = llm_dec.api_calls
            rec_id = llm_dec.record_id
            perc = llm_dec.perception
            just = llm_dec.justification
            raw_txt = llm_dec.raw_llm_text

        if allow_write_back and self.semantic_index is not None and self.allow_tier2_write_back and not fb2:
            self.semantic_index.add(query, weights2, eff_strat)

        return CascadeDecision(
            record_id=rec_id,
            task_description=query,
            perception=perc,
            weights=weights2,
            strategy=eff_strat,
            justification=just,
            fallback_triggered=fb2,
            fallback_reason=fb_reason2,
            ranking=ranking,
            latency_seconds=max(0.0, t0_elapsed + t1_lat_s + t2_lat_s + score_elapsed),
            api_calls=api_calls2,
            raw_llm_text=raw_txt,
            prompt_tokens=in_tok2,
            completion_tokens=out_tok2,
            tier="llm",
            tier1_confidence=p1_conf,
            routing_overhead_seconds=t0_elapsed + t1_lat_s,
        )
