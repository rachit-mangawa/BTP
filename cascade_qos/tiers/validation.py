"""Deterministic validation gate with degenerate-weight threshold."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from cascade_qos.data.tasks import get_lookup_weights

DEGENERATE_SINGLE_ATTR_THRESHOLD = 0.85
DEFAULT_FALLBACK_STRATEGY = "topsis"
DEFAULT_TOOL_MENU = ("weighted_sum", "topsis", "skyline_then_topsis")


def default_degenerate_threshold(n_attributes: int) -> float:
    """Scale the single-attribute concentration bar with attribute count."""
    if n_attributes <= 2:
        return 0.95
    if n_attributes <= 5:
        return 0.90
    return DEGENERATE_SINGLE_ATTR_THRESHOLD


@dataclass
class ValidationResult:
    weights: dict
    strategy: str
    justification: str
    fallback_triggered: bool
    fallback_reason: Optional[str]


def _fallback(
    task_description: str,
    reason: str,
    attribute_cols: Sequence[str],
    fallback_strategy: str = DEFAULT_FALLBACK_STRATEGY,
) -> ValidationResult:
    weights = get_lookup_weights(task_description, fallback="nearest")
    weights = {c: weights.get(c, 0.0) for c in attribute_cols}
    total = sum(weights.values())
    if total <= 0:
        weights = {c: 1.0 / len(attribute_cols) for c in attribute_cols}
    else:
        weights = {c: v / total for c, v in weights.items()}
    return ValidationResult(
        weights=weights,
        strategy=fallback_strategy,
        justification=f"[FALLBACK] {reason}",
        fallback_triggered=True,
        fallback_reason=reason,
    )


def validate_agent_output(
    parsed: Optional[dict],
    task_description: str,
    attribute_cols: Sequence[str],
    tool_menu: Sequence[str] = DEFAULT_TOOL_MENU,
    degenerate_threshold: Optional[float] = None,
) -> ValidationResult:
    """Validate and normalize parsed intent output, falling back on invalid or degenerate weights."""
    if parsed is None:
        return _fallback(task_description, "LLM response was not parseable JSON", attribute_cols)

    strategy = parsed.get("strategy")
    if not isinstance(strategy, str) or strategy not in tool_menu:
        return _fallback(
            task_description,
            f"strategy field missing or not in allowed menu {tuple(tool_menu)}: {strategy!r}",
            attribute_cols,
        )

    weights = parsed.get("weights")
    if not isinstance(weights, dict) or len(weights) == 0:
        return _fallback(task_description, "weights field missing or not a non-empty object", attribute_cols)

    known = set(attribute_cols)
    unknown_keys = set(weights.keys()) - known
    if unknown_keys:
        return _fallback(
            task_description,
            f"weights referenced unknown attribute(s): {sorted(unknown_keys)}",
            attribute_cols,
        )

    try:
        numeric_weights = {k: float(v) for k, v in weights.items()}
    except (TypeError, ValueError):
        return _fallback(task_description, "weights contained a non-numeric value", attribute_cols)

    if any(v < 0 for v in numeric_weights.values()):
        return _fallback(task_description, "weights contained a negative value", attribute_cols)

    full_weights = {c: numeric_weights.get(c, 0.0) for c in attribute_cols}
    total = sum(full_weights.values())
    if total <= 1e-9:
        return _fallback(task_description, "weights summed to (numerically) zero", attribute_cols)

    normalized = {c: v / total for c, v in full_weights.items()}
    max_attr, max_weight = max(normalized.items(), key=lambda kv: kv[1])
    threshold = (
        degenerate_threshold
        if degenerate_threshold is not None
        else default_degenerate_threshold(len(attribute_cols))
    )
    if max_weight > threshold:
        return _fallback(
            task_description,
            f"degenerate weights: {max_attr}={max_weight:.3f} > {threshold:.2f}",
            attribute_cols,
        )

    return ValidationResult(
        weights=normalized,
        strategy=strategy,
        justification=str(parsed.get("justification", "")),
        fallback_triggered=False,
        fallback_reason=None,
    )
