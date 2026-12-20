"""Evaluation metrics for quality, drift, latency, escalation, and stability."""
from __future__ import annotations

from dataclasses import dataclass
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
