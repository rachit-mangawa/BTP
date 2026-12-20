"""Evaluation metrics for quality, drift, latency, escalation, and stability."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


def regret(
    pool: pd.DataFrame,
    method_scores: pd.Series,
    reference_weights: dict,
    attribute_cols: Sequence[str],
) -> float:
    """Regret = best reference-weighted score minus chosen service's reference-weighted score."""
    ref_scores = pool.loc[:, list(attribute_cols)].to_numpy(dtype=float) @ np.array(
        [reference_weights[c] for c in attribute_cols], dtype=float
    )
    ref_series = pd.Series(ref_scores, index=pool.index)
    method_top1 = method_scores.sort_values(ascending=False).index[0]
    return float(ref_series.max() - ref_series.loc[method_top1])


@dataclass
class AdaptationLagResult:
    lag_rounds: Optional[int]
    censored: bool
    active_recommendation_trace: List[object]


def adaptation_lag(
    pools: List[pd.DataFrame],
    target_service_id: object,
    degrade_start_round: int,
    decide_fn: Callable[[pd.DataFrame], object],
    reevaluation_period: Optional[int] = None,
    drift_alert_fn: Optional[Callable[[pd.DataFrame, int], bool]] = None,
) -> AdaptationLagResult:
    """Rounds after drift onset until the active recommendation stops being target_service_id."""
    n_rounds = len(pools)
    trace: List[object] = []
    active = None
    for i in range(n_rounds):
        should_reevaluate = (
            reevaluation_period is None
            or i % reevaluation_period == 0
            or active is None
            or (drift_alert_fn is not None and drift_alert_fn(pools[i], i))
        )
        if should_reevaluate:
            active = decide_fn(pools[i])
        trace.append(active)

    for i in range(degrade_start_round, n_rounds):
        if trace[i] != target_service_id:
            return AdaptationLagResult(
                lag_rounds=i - degrade_start_round, censored=False, active_recommendation_trace=trace
            )
    return AdaptationLagResult(lag_rounds=None, censored=True, active_recommendation_trace=trace)


def stability(top_choices: Sequence[object]) -> float:
    """Disagreement rate across repeated identical runs (0.0 = identical, approaching 1.0 = unstable)."""
    if len(top_choices) == 0:
        return 0.0
    counts: dict = {}
    for c in top_choices:
        counts[c] = counts.get(c, 0) + 1
    return 1.0 - (max(counts.values()) / len(top_choices))


def fallback_trigger_rate(fallback_flags: Sequence[bool]) -> float:
    if len(fallback_flags) == 0:
        return 0.0
    return float(sum(bool(f) for f in fallback_flags) / len(fallback_flags))


@dataclass
class DecisionCostSummary:
    mean_latency_seconds: float
    mean_api_calls: float
    n_decisions: int


def summarize_decision_cost(latencies: Sequence[float], api_calls: Sequence[int]) -> DecisionCostSummary:
    if len(latencies) == 0:
        return DecisionCostSummary(0.0, 0.0, 0)
    return DecisionCostSummary(
        mean_latency_seconds=float(np.mean(latencies)),
        mean_api_calls=float(np.mean(api_calls)),
        n_decisions=len(latencies),
    )


@dataclass
class MeanCI:
    mean: float
    lower: float
    upper: float
    n: int

    def __str__(self) -> str:
        if self.n == 0:
            return "n/a"
        return f"{self.mean:.4f} [{self.lower:.4f}, {self.upper:.4f}] (n={self.n})"


def mean_confidence_interval(values: Sequence[float], confidence: float = 0.95) -> MeanCI:
    from scipy import stats

    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return MeanCI(mean=float("nan"), lower=float("nan"), upper=float("nan"), n=0)
    if n == 1:
        return MeanCI(mean=float(arr[0]), lower=float(arr[0]), upper=float(arr[0]), n=1)
    mean = float(np.mean(arr))
    margin = stats.sem(arr) * stats.t.ppf((1 + confidence) / 2.0, n - 1)
    return MeanCI(mean=mean, lower=mean - margin, upper=mean + margin, n=n)


def top1_hit_rate(regrets: Sequence[float], tol: float = 1e-9) -> float:
    arr = np.asarray(regrets, dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(np.mean(arr <= tol)) if len(arr) > 0 else 0.0


def cumulative_drift_regret(round_regrets: Sequence[float], start_round: int = 0) -> float:
    if len(round_regrets) == 0 or start_round >= len(round_regrets):
        return 0.0
    arr = np.asarray(round_regrets[max(0, start_round):], dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(np.sum(arr)) if len(arr) > 0 else 0.0


def latency_percentiles(latencies: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(latencies, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (0.0, 0.0)
    return (float(np.percentile(arr, 50)), float(np.percentile(arr, 95)))


def latency_percentiles_by_pass(
    latencies: Sequence[float],
    pass_kinds: Sequence[str],
) -> Dict[str, Tuple[float, float]]:
    grouped: Dict[str, List[float]] = {}
    for lat, pk in zip(latencies, pass_kinds):
        grouped.setdefault(pk, []).append(float(lat))
    return {pk: latency_percentiles(vals) for pk, vals in grouped.items()}


def escalation_rate(
    tiers: Sequence[str],
    pass_kinds: Optional[Sequence[str]] = None,
) -> Union[float, Dict[str, float]]:
    if pass_kinds is None:
        return float(sum(t == "llm" for t in tiers) / len(tiers)) if len(tiers) else 0.0
    grouped: Dict[str, List[str]] = {}
    for t, pk in zip(tiers, pass_kinds):
        grouped.setdefault(pk, []).append(t)
    return {pk: float(sum(x == "llm" for x in vals) / len(vals)) for pk, vals in grouped.items()}


def tier_traffic_split(tiers: Sequence[str]) -> Dict[str, float]:
    n = len(tiers)
    if n == 0:
        return {"index": 0.0, "laya": 0.0, "llm": 0.0}
    return {key: float(sum(t == key for t in tiers) * 100.0 / n) for key in ("index", "laya", "llm")}


def silent_mistake_rate(
    tiers: Sequence[str],
    regrets: Sequence[float],
    regret_threshold: float = 0.05,
) -> float:
    laya_regrets = [float(r) for t, r in zip(tiers, regrets) if t == "laya"]
    if len(laya_regrets) == 0:
        return 0.0
    return float(sum(r > regret_threshold for r in laya_regrets) / len(laya_regrets))


def cost_quality_curve(
    confidences: Sequence[float],
    laya_regrets: Sequence[float],
    llm_regrets: Sequence[float],
    thresholds: Sequence[float],
) -> List[Tuple[float, float, float]]:
    conf_arr = np.asarray(confidences, dtype=float)
    laya_arr = np.asarray(laya_regrets, dtype=float)
    llm_arr = np.asarray(llm_regrets, dtype=float)
    if len(conf_arr) == 0:
        return [(float(thr), 0.0, 0.0) for thr in thresholds]
    results: List[Tuple[float, float, float]] = []
    for thr in thresholds:
        escalated = conf_arr < thr
        results.append((float(thr), float(np.mean(escalated)), float(np.mean(np.where(escalated, llm_arr, laya_arr)))))
    return results


def random_router_baseline(
    laya_regrets: Sequence[float],
    llm_regrets: Sequence[float],
    escalation_rates: Sequence[float],
    n_trials: int = 200,
    seed: int = 42,
) -> List[Tuple[float, float, float]]:
    laya_arr = np.asarray(laya_regrets, dtype=float)
    llm_arr = np.asarray(llm_regrets, dtype=float)
    n = len(laya_arr)
    if n == 0:
        return [(float(rate), 0.0, 0.0) for rate in escalation_rates]
    rng = np.random.default_rng(seed)
    results: List[Tuple[float, float, float]] = []
    for rate in escalation_rates:
        trial_means = [
            float(np.mean(np.where(rng.random(n) < rate, llm_arr, laya_arr)))
            for _ in range(n_trials)
        ]
        results.append((float(rate), float(np.mean(trial_means)), float(np.std(trial_means))))
    return results


def ndcg_at_k(
    pool: pd.DataFrame,
    method_scores: pd.Series,
    reference_weights: dict,
    attribute_cols: Sequence[str],
    k: int = 5,
) -> float:
    ref_vals = pool.loc[:, list(attribute_cols)].to_numpy(dtype=float) @ np.array(
        [reference_weights[c] for c in attribute_cols], dtype=float
    )
    ref_series = pd.Series(ref_vals, index=pool.index)
    top_k = min(k, len(pool))
    if top_k == 0:
        return 0.0
    pred_order = method_scores.sort_values(ascending=False).index[:top_k]
    ideal_order = ref_series.sort_values(ascending=False).index[:top_k]
    discounts = np.log2(np.arange(2, top_k + 2, dtype=float))
    dcg = float(np.sum(ref_series.loc[pred_order].to_numpy(dtype=float) / discounts))
    idcg = float(np.sum(ref_series.loc[ideal_order].to_numpy(dtype=float) / discounts))
    return float(dcg / idcg) if idcg > 1e-12 else 1.0


def weight_mae(
    predicted_weights: Dict[str, float],
    reference_weights: Dict[str, float],
    attribute_cols: Sequence[str],
) -> Dict[str, float]:
    return {
        c: abs(float(predicted_weights.get(c, 0.0)) - float(reference_weights.get(c, 0.0)))
        for c in attribute_cols
    }


def weight_cosine_similarity(
    predicted_weights: Dict[str, float],
    reference_weights: Dict[str, float],
    attribute_cols: Sequence[str],
) -> float:
    p = np.array([float(predicted_weights.get(c, 0.0)) for c in attribute_cols], dtype=float)
    r = np.array([float(reference_weights.get(c, 0.0)) for c in attribute_cols], dtype=float)
    denom = float(np.linalg.norm(p) * np.linalg.norm(r))
    return float(np.dot(p, r) / denom) if denom > 1e-12 else 0.0


def selected_service_qos(
    pool: pd.DataFrame,
    method_scores: pd.Series,
    attribute_cols: Sequence[str],
) -> Dict[str, float]:
    top_id = method_scores.sort_values(ascending=False).index[0]
    row = pool.loc[top_id, list(attribute_cols)]
    return {c: float(row[c]) for c in attribute_cols}


def dollar_cost_per_1k(
    prompt_tokens: Sequence[int],
    completion_tokens: Sequence[int],
    tiers: Sequence[str],
    input_per_1m_usd: float = 0.40,
    output_per_1m_usd: float = 0.40,
    tier1_per_1k_calls_usd: float = 0.05,
) -> float:
    n = len(tiers)
    if n == 0:
        return 0.0
    in_tok = float(sum(prompt_tokens))
    out_tok = float(sum(completion_tokens))
    t2_cost = (in_tok / 1e6) * input_per_1m_usd + (out_tok / 1e6) * output_per_1m_usd
    t1_calls = sum(1 for t in tiers if t in ("laya", "llm"))
    t1_cost = (t1_calls / 1000.0) * tier1_per_1k_calls_usd
    return float(((t2_cost + t1_cost) / n) * 1000.0)


def expected_calibration_error(
    confidences: Sequence[float],
    regrets: Sequence[float],
    regret_threshold: float = 0.05,
    n_bins: int = 10,
) -> Tuple[float, pd.DataFrame]:
    conf = np.asarray(confidences, dtype=float)
    acc = (np.asarray(regrets, dtype=float) <= regret_threshold).astype(float)
    valid = ~np.isnan(conf) & ~np.isnan(acc)
    conf, acc = conf[valid], acc[valid]
    if len(conf) == 0:
        return 0.0, pd.DataFrame(columns=["bin_center", "mean_conf", "empirical_acc", "count"])
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mc = float(np.mean(conf[mask]))
            ea = float(np.mean(acc[mask]))
            ece += (cnt / len(conf)) * abs(mc - ea)
            rows.append({"bin_center": 0.5 * (lo + hi), "mean_conf": mc, "empirical_acc": ea, "count": cnt})
    return float(ece), pd.DataFrame(rows)


def aurc(escalation_rates: Sequence[float], regrets: Sequence[float]) -> float:
    if len(escalation_rates) < 2:
        return float(np.mean(regrets)) if len(regrets) else 0.0
    order = np.argsort(escalation_rates)
    x = np.asarray(escalation_rates, dtype=float)[order]
    y = np.asarray(regrets, dtype=float)[order]
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz(y, x))


def cost_save_at_matched_quality(
    curve_rows: Sequence[Tuple[float, float, float]],
    reference_regret: float,
    tier1_cost_per_1k: float = 0.0,
    tier2_cost_per_1k: Optional[float] = None,
) -> float:
    if tier2_cost_per_1k is not None and tier2_cost_per_1k > 0:
        eligible = [
            max(0.0, 1.0 - (tier1_cost_per_1k + esc * tier2_cost_per_1k) / tier2_cost_per_1k)
            for _, esc, reg in curve_rows
            if reg <= reference_regret + 1e-12
        ]
    else:
        eligible = [1.0 - esc for _, esc, reg in curve_rows if reg <= reference_regret + 1e-12]
    return float(max(eligible) * 100.0) if eligible else 0.0


def gap_at_oracle(cascade_regret: float, oracle_regret: float = 0.0) -> float:
    return float(cascade_regret - oracle_regret)


def write_back_poison_rate(
    tiers: Sequence[str],
    regrets: Sequence[float],
    regret_threshold: float = 0.05,
) -> float:
    idx_regrets = [float(r) for t, r in zip(tiers, regrets) if t == "index"]
    if not idx_regrets:
        return 0.0
    return float(sum(r > regret_threshold for r in idx_regrets) / len(idx_regrets))


def attribute_failure_mode(
    tier: str,
    regret_val: float,
    predicted_weights: Dict[str, float],
    reference_weights: Dict[str, float],
    predicted_strategy: str,
    oracle_strategy: str,
    attribute_cols: Sequence[str],
    regret_threshold: float = 0.05,
) -> str:
    if regret_val <= regret_threshold:
        return "none"
    if tier == "index":
        return "tier0_collision"
    cos_sim = weight_cosine_similarity(predicted_weights, reference_weights, attribute_cols)
    if cos_sim >= 0.90 and predicted_strategy != oracle_strategy:
        return "strategy_mismatch"
    if tier in ("baseline", "naive_cache"):
        return "baseline_error"
    if tier == "laya":
        return "tier1_silent_mistake"
    return "tier2_reasoning_error"


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> MeanCI:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return MeanCI(mean=float("nan"), lower=float("nan"), upper=float("nan"), n=0)
    if n == 1:
        return MeanCI(mean=float(arr[0]), lower=float(arr[0]), upper=float(arr[0]), n=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    return MeanCI(
        mean=float(np.mean(arr)),
        lower=float(np.percentile(boot_means, alpha * 100.0)),
        upper=float(np.percentile(boot_means, (1.0 - alpha) * 100.0)),
        n=n,
    )


def wilcoxon_p_value(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy import stats

    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = ~np.isnan(xa) & ~np.isnan(ya)
    diff = xa[mask] - ya[mask]
    diff = diff[np.abs(diff) > 1e-12]
    if len(diff) < 2:
        return 1.0
    try:
        _, p = stats.wilcoxon(diff)
        return float(p)
    except ValueError:
        return 1.0


def warm_t0_hit_rate(
    tier_used: Sequence[str],
    pass_kinds: Optional[Sequence[str]] = None,
    warm_label: str = "warm",
    index_tier: str = "index",
) -> float:
    if pass_kinds is not None:
        if len(tier_used) != len(pass_kinds):
            raise ValueError("tier_used and pass_kinds must have equal length")
        warm_tiers = [t for t, pk in zip(tier_used, pass_kinds) if pk == warm_label]
    else:
        warm_tiers = list(tier_used)
    if not warm_tiers:
        return 0.0
    hits = sum(1 for t in warm_tiers if t == index_tier)
    return float(hits / len(warm_tiers))


def binary_expected_calibration_error(
    probs: Sequence[float],
    targets: Sequence[float],
    n_bins: int = 10,
) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(targets, dtype=float)
    if len(p) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (p >= lo) & (p <= hi) if idx == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def brier_score(probs: Sequence[float], targets: Sequence[float]) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(targets, dtype=float)
    if len(p) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def best_per_pool_oracle_utility(
    pool: Union["CandidatePool", pd.DataFrame],
    reference_weights: dict,
    attribute_cols: Sequence[str],
) -> float:
    """Evaluate weighted_sum, topsis, and skyline_then_topsis under one common ground-truth weighted-sum utility."""
    from cascade_qos.mcdm.dispatch import score_pool
    from cascade_qos.types import CandidatePool

    cols = list(attribute_cols)
    if isinstance(pool, CandidatePool):
        pool_obj = pool
        df = pool.df
    else:
        df = pool
        pool_obj = CandidatePool(df, cols)

    if len(df) == 0:
        return 0.0

    w = np.array([float(reference_weights[c]) for c in cols], dtype=float)
    w_sum = float(w.sum())
    if w_sum > 0.0 and not np.isclose(w_sum, 1.0, atol=1e-6):
        w = w / w_sum

    ref_scores = df.loc[:, cols].to_numpy(dtype=float) @ w
    ref_series = pd.Series(ref_scores, index=df.index)

    best_u = float("-inf")
    for op in ("weighted_sum", "topsis", "skyline_then_topsis"):
        op_scores = score_pool(pool_obj, reference_weights, op)
        top_idx = op_scores.sort_values(ascending=False).index[0]
        u = float(ref_series.loc[top_idx])
        if u > best_u:
            best_u = u
    return best_u


DEFAULT_LOCKED_NADIR: Tuple[float, float, float] = (0.10, 0.30, 1000.0)

PRICING_TABLE_DATED: Dict[str, Dict[str, Dict[str, float]]] = {
    "2026-12": {
        "default": {
            "input_per_1m_usd": 0.40,
            "output_per_1m_usd": 0.40,
            "tier1_per_1k_calls_usd": 0.05,
        },
        "gpt-4o-mini": {
            "input_per_1m_usd": 0.15,
            "output_per_1m_usd": 0.60,
            "tier1_per_1k_calls_usd": 0.05,
        },
        "gemini-2.5-flash": {
            "input_per_1m_usd": 0.30,
            "output_per_1m_usd": 2.50,
            "tier1_per_1k_calls_usd": 0.05,
        },
    }
}

_REGRET_PROFILE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "cost_first": {
        "selection_quality_regret": 0.15,
        "cost_regret": 0.40,
        "latency_sla_regret": 0.10,
        "routing_escalation_regret": 0.20,
        "cache_poisoning_regret": 0.05,
        "drift_regret": 0.05,
        "instability_missingness_regret": 0.025,
        "mcdm_operator_regret": 0.025,
    },
    "latency_critical": {
        "selection_quality_regret": 0.15,
        "cost_regret": 0.10,
        "latency_sla_regret": 0.45,
        "routing_escalation_regret": 0.15,
        "cache_poisoning_regret": 0.05,
        "drift_regret": 0.05,
        "instability_missingness_regret": 0.025,
        "mcdm_operator_regret": 0.025,
    },
    "accuracy_first": {
        "selection_quality_regret": 0.40,
        "cost_regret": 0.04,
        "latency_sla_regret": 0.03,
        "routing_escalation_regret": 0.03,
        "cache_poisoning_regret": 0.15,
        "drift_regret": 0.15,
        "instability_missingness_regret": 0.10,
        "mcdm_operator_regret": 0.10,
    },
}

_REGRET_NORM_SCALES: Dict[str, float] = {
    "selection_quality_regret": 1.0,
    "cost_regret": DEFAULT_LOCKED_NADIR[1],
    "latency_sla_regret": 1.0,
    "routing_escalation_regret": 1.0,
    "cache_poisoning_regret": 1.0,
    "drift_regret": 1.0,
    "instability_missingness_regret": 1.0,
    "mcdm_operator_regret": 1.0,
}


def compute_regret_vector(
    quality_regret: float,
    cost_usd_per_1k: float,
    oracle_cost_usd_per_1k: float,
    latency_ms: float,
    sla_latency_ms: float,
    *,
    escalation_regret: float = 0.0,
    cache_poison_regret: float = 0.0,
    drift_regret: float = 0.0,
    instability_regret: float = 0.0,
    mcdm_operator_regret: float = 0.0,
) -> Dict[str, float]:
    """Compute the 8-dimensional non-negative regret vector for a decision or run."""
    sla = max(float(sla_latency_ms), 1e-9)
    return {
        "selection_quality_regret": max(0.0, float(quality_regret)),
        "cost_regret": max(0.0, float(cost_usd_per_1k) - float(oracle_cost_usd_per_1k)),
        "latency_sla_regret": max(0.0, (float(latency_ms) - float(sla_latency_ms)) / sla),
        "routing_escalation_regret": max(0.0, float(escalation_regret)),
        "cache_poisoning_regret": max(0.0, float(cache_poison_regret)),
        "drift_regret": max(0.0, float(drift_regret)),
        "instability_missingness_regret": max(0.0, float(instability_regret)),
        "mcdm_operator_regret": max(0.0, float(mcdm_operator_regret)),
    }


def composite_regret_profiles(regret_vec: Dict[str, float]) -> Dict[str, float]:
    """Aggregate an 8D regret vector into 3 normalized [0, 1] stakeholder profiles."""
    out: Dict[str, float] = {}
    for profile, weights in _REGRET_PROFILE_WEIGHTS.items():
        score = 0.0
        for dim, w in weights.items():
            raw = max(0.0, float(regret_vec.get(dim, 0.0)))
            scale = _REGRET_NORM_SCALES.get(dim, 1.0)
            score += w * min(1.0, raw / scale)
        out[profile] = float(score)
    return out


def _hv_2d(pts: np.ndarray, nadir_xy: Tuple[float, float]) -> float:
    """Exact 2D minimization hypervolume dominated by pts with respect to nadir_xy."""
    if len(pts) == 0:
        return 0.0
    order = np.argsort(pts[:, 0], kind="mergesort")
    sorted_pts = pts[order]
    nx, ny = float(nadir_xy[0]), float(nadir_xy[1])
    area = 0.0
    best_y = ny
    for i in range(len(sorted_pts)):
        x_i, y_i = float(sorted_pts[i, 0]), float(sorted_pts[i, 1])
        if y_i < best_y:
            area += (nx - x_i) * (best_y - y_i)
            best_y = y_i
    return float(area)


def pareto_hypervolume(
    points: np.ndarray,
    nadir: Tuple[float, float, float] = DEFAULT_LOCKED_NADIR,
) -> float:
    """Exact 3D minimization Pareto hypervolume relative to a locked nadir point."""
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return 0.0
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points, got shape {arr.shape}")

    n_arr = np.asarray(nadir, dtype=float)
    mask = np.all(arr < n_arr, axis=1) & np.all(~np.isnan(arr), axis=1)
    valid = arr[mask]
    if len(valid) == 0:
        return 0.0

    # Sort by z ascending and sweep slices along z up to nadir[2]
    order = np.argsort(valid[:, 2], kind="mergesort")
    z_sorted = valid[order]
    hv = 0.0
    n_pts = len(z_sorted)
    for i in range(n_pts):
        z_cur = float(z_sorted[i, 2])
        z_next = float(z_sorted[i + 1, 2]) if i + 1 < n_pts else float(n_arr[2])
        dz = z_next - z_cur
        if dz > 0.0:
            hv += dz * _hv_2d(z_sorted[: i + 1, :2], (float(n_arr[0]), float(n_arr[1])))
    return float(hv)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down multiplicity-adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj_sorted = [0.0] * m
    running_max = 0.0
    for k, idx in enumerate(order):
        raw = float(p_values[idx]) * (m - k)
        running_max = min(1.0, max(running_max, raw))
        adj_sorted[k] = running_max
    out = [0.0] * m
    for k, idx in enumerate(order):
        out[idx] = adj_sorted[k]
    return out


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Non-parametric Cliff's delta effect size in [-1.0, 1.0]."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    xa = xa[~np.isnan(xa)]
    ya = ya[~np.isnan(ya)]
    if len(xa) == 0 or len(ya) == 0:
        return 0.0
    diff = xa[:, None] - ya[None, :]
    n_pos = int(np.sum(diff > 0))
    n_neg = int(np.sum(diff < 0))
    return float((n_pos - n_neg) / (len(xa) * len(ya)))


@dataclass
class MedianCI:
    median: float
    lower: float
    upper: float
    n: int


def paired_median_diff_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> MedianCI:
    """Paired median difference (x - y) with percentile bootstrap confidence interval."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = ~np.isnan(xa) & ~np.isnan(ya)
    diff = xa[mask] - ya[mask]
    n = len(diff)
    if n == 0:
        return MedianCI(median=float("nan"), lower=float("nan"), upper=float("nan"), n=0)
    if n == 1:
        val = float(diff[0])
        return MedianCI(median=val, lower=val, upper=val, n=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_meds = np.median(diff[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    return MedianCI(
        median=float(np.median(diff)),
        lower=float(np.percentile(boot_meds, alpha * 100.0)),
        upper=float(np.percentile(boot_meds, (1.0 - alpha) * 100.0)),
        n=n,
    )


def latency_p50_p95_p99(latencies: Sequence[float]) -> Tuple[float, float, float]:
    """Return (p50, p95, p99) percentiles for latencies, ignoring NaNs."""
    arr = np.asarray(latencies, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (0.0, 0.0, 0.0)
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)),
    )


def summarize_token_latency_cost(
    prompt_tokens: Sequence[int],
    completion_tokens: Sequence[int],
    tiers: Sequence[str],
    latencies_ms: Sequence[float],
    pricing_version: str = "2026-12",
    model: str = "default",
) -> Dict[str, float]:
    """Summarize exact token counts, Tier-2 escalation %, tail latencies, and dated $/1k cost."""
    table = PRICING_TABLE_DATED.get(pricing_version, PRICING_TABLE_DATED["2026-12"])
    rates = table.get(model, table["default"])
    n = len(tiers)
    p50, p95, p99 = latency_p50_p95_p99(latencies_ms)
    prompt_total = int(sum(int(t) for t in prompt_tokens))
    completion_total = int(sum(int(t) for t in completion_tokens))
    esc_pct = float(escalation_rate(tiers) * 100.0) if n > 0 else 0.0
    cost_1k = dollar_cost_per_1k(
        prompt_tokens,
        completion_tokens,
        tiers,
        input_per_1m_usd=rates["input_per_1m_usd"],
        output_per_1m_usd=rates["output_per_1m_usd"],
        tier1_per_1k_calls_usd=rates["tier1_per_1k_calls_usd"],
    )
    return {
        "prompt_tokens_total": float(prompt_total),
        "completion_tokens_total": float(completion_total),
        "mean_prompt_tokens": float(prompt_total / n) if n > 0 else 0.0,
        "mean_completion_tokens": float(completion_total / n) if n > 0 else 0.0,
        "tier2_escalation_pct": esc_pct,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "latency_p99_ms": p99,
        "cost_usd_per_1k": cost_1k,
    }


def _is_valid_weights_json(val: object) -> bool:
    if not isinstance(val, str):
        return False
    try:
        parsed = json.loads(val)
    except (ValueError, TypeError):
        return False
    if not isinstance(parsed, dict) or not parsed:
        return False
    try:
        vals = [float(v) for v in parsed.values()]
    except (ValueError, TypeError):
        return False
    return all(np.isfinite(v) and v >= 0.0 for v in vals) and sum(vals) > 0.0


def build_no_query_untouched_table(records_by_regime: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the 'No Query Left Untouched' compliance table across evaluation regimes."""
    rows: List[Dict[str, object]] = []
    for regime, df in records_by_regime.items():
        n = len(df)
        if n == 0:
            rows.append(
                {
                    "regime": regime,
                    "n_queries": 0,
                    "valid_weight_vectors_pct": float("nan"),
                    "deterministic_fallback_pct": float("nan"),
                    "max_single_query_regret": float("nan"),
                    "p99_latency_ms": float("nan"),
                }
            )
            continue

        if "valid_weights" in df.columns:
            valid_pct = float(df["valid_weights"].astype(bool).mean() * 100.0)
        elif "valid_weight_vector" in df.columns:
            valid_pct = float(df["valid_weight_vector"].astype(bool).mean() * 100.0)
        elif "weights_json" in df.columns:
            valid_pct = float(df["weights_json"].map(_is_valid_weights_json).mean() * 100.0)
        else:
            valid_pct = float("nan")

        if "fallback_triggered" in df.columns:
            fb_pct = float(df["fallback_triggered"].astype(bool).mean() * 100.0)
        elif "deterministic_fallback" in df.columns:
            fb_pct = float(df["deterministic_fallback"].astype(bool).mean() * 100.0)
        else:
            fb_pct = float("nan")

        if "regret" in df.columns:
            max_reg = float(pd.to_numeric(df["regret"], errors="coerce").max())
        else:
            max_reg = float("nan")

        if "latency_ms" in df.columns:
            lat_ms = pd.to_numeric(df["latency_ms"], errors="coerce").dropna().to_numpy(dtype=float)
        elif "latency_seconds" in df.columns:
            lat_ms = pd.to_numeric(df["latency_seconds"], errors="coerce").dropna().to_numpy(dtype=float) * 1000.0
        else:
            lat_ms = np.array([], dtype=float)
        p99_ms = latency_p50_p95_p99(lat_ms)[2] if len(lat_ms) > 0 else float("nan")

        rows.append(
            {
                "regime": regime,
                "n_queries": int(n),
                "valid_weight_vectors_pct": valid_pct,
                "deterministic_fallback_pct": fb_pct,
                "max_single_query_regret": max_reg,
                "p99_latency_ms": p99_ms,
            }
        )
    return pd.DataFrame(rows)


def crc_threshold_raw(
    confs: Sequence[float],
    losses: Sequence[float],
    alpha: float = 0.05,
) -> float:
    """Finite-sample Conformal Risk Control threshold on raw confidence scores.

    Finds the smallest candidate threshold ``tau`` among observed confidence
    scores such that ``(sum_admitted_loss + 1.0) / (n + 1.0) <= alpha``, where
    ``n = len(confs)`` and ``sum_admitted_loss`` sums ``losses[i]`` over
    ``confs[i] >= tau``. Returns ``1.0`` if empty or infeasible.
    """
    if len(confs) != len(losses):
        raise ValueError(f"confs and losses must have equal length, got {len(confs)} and {len(losses)}")
    n = len(confs)
    if n == 0:
        return 1.0
    conf_arr = np.asarray(confs, dtype=float)
    loss_arr = np.asarray(losses, dtype=float)
    for t in sorted(set(float(c) for c in conf_arr)):
        sum_admitted_loss = float(loss_arr[conf_arr >= t].sum())
        if (sum_admitted_loss + 1.0) / (n + 1.0) <= alpha:
            return float(t)
    return 1.0

