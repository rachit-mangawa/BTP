"""Evaluation protocols: backward-compatible re-export shim for stable, drift_eval, and stress."""
from __future__ import annotations

from cascade_qos.eval.drift_eval import (
    DRIFT_CONDITIONS,
    DRIFT_KEY_COLUMNS,
    DRIFT_RESULT_FIELDS,
    run_drift_protocol,
    run_wsdream2_drift_protocol,
)
from cascade_qos.eval.stable import (
    STABLE_CONDITIONS,
    STABLE_KEY_COLUMNS,
    STABLE_RESULT_FIELDS,
    _baseline_result,
    _controller_result,
    _execute_trials,
    run_stable_protocol,
)
from cascade_qos.eval.stress import (
    StabilityResult,
    run_missingness_protocol,
    run_online_stream_protocol,
    run_scalability_protocol,
    run_stability_protocol,
    run_threshold_grid_protocol,
)

__all__ = [
    "STABLE_CONDITIONS",
    "STABLE_KEY_COLUMNS",
    "STABLE_RESULT_FIELDS",
    "DRIFT_CONDITIONS",
    "DRIFT_KEY_COLUMNS",
    "DRIFT_RESULT_FIELDS",
    "StabilityResult",
    "run_stable_protocol",
    "run_drift_protocol",
    "run_wsdream2_drift_protocol",
    "run_stability_protocol",
    "run_scalability_protocol",
    "run_missingness_protocol",
    "run_online_stream_protocol",
    "run_threshold_grid_protocol",
]
