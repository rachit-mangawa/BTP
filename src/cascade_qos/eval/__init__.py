"""Evaluation protocols, drift simulation, metrics, and resumable storage."""
from __future__ import annotations

from cascade_qos.eval.drift import (
    DriftSequence,
    find_common_top_choice,
    make_drift_alert_fn,
    simulate_drift_sequence,
    wsdream2_to_drift_sequence,
)
from cascade_qos.eval.metrics import (
    AdaptationLagResult,
    DecisionCostSummary,
    MeanCI,
    adaptation_lag,
    cost_quality_curve,
    crc_threshold_raw,
    cumulative_drift_regret,
    escalation_rate,
    fallback_trigger_rate,
    latency_percentiles,
    latency_percentiles_by_pass,
    mean_confidence_interval,
    random_router_baseline,
    regret,
    silent_mistake_rate,
    stability,
    summarize_decision_cost,
    tier_traffic_split,
    top1_hit_rate,
)
from cascade_qos.eval.drift_eval import (
    DRIFT_CONDITIONS,
    DRIFT_KEY_COLUMNS,
    DRIFT_RESULT_FIELDS,
    run_drift_protocol,
)
from cascade_qos.eval.stable import (
    STABLE_CONDITIONS,
    STABLE_KEY_COLUMNS,
    STABLE_RESULT_FIELDS,
    run_stable_protocol,
)
from cascade_qos.eval.stress import StabilityResult, run_stability_protocol
from cascade_qos.eval.storage import CsvStorage, ExperimentStorage

__all__ = [
    "DriftSequence",
    "find_common_top_choice",
    "make_drift_alert_fn",
    "simulate_drift_sequence",
    "wsdream2_to_drift_sequence",
    "AdaptationLagResult",
    "DecisionCostSummary",
    "MeanCI",
    "adaptation_lag",
    "cost_quality_curve",
    "crc_threshold_raw",
    "cumulative_drift_regret",
    "escalation_rate",
    "fallback_trigger_rate",
    "latency_percentiles",
    "latency_percentiles_by_pass",
    "mean_confidence_interval",
    "random_router_baseline",
    "regret",
    "silent_mistake_rate",
    "stability",
    "summarize_decision_cost",
    "tier_traffic_split",
    "top1_hit_rate",
    "DRIFT_CONDITIONS",
    "DRIFT_KEY_COLUMNS",
    "DRIFT_RESULT_FIELDS",
    "STABLE_CONDITIONS",
    "STABLE_KEY_COLUMNS",
    "STABLE_RESULT_FIELDS",
    "StabilityResult",
    "run_drift_protocol",
    "run_stability_protocol",
    "run_stable_protocol",
    "CsvStorage",
    "ExperimentStorage",
]
