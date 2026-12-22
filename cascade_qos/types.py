"""Shared constants, dataclasses, and Protocols for cascade_qos."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd

QWS_ATTRIBUTE_COLUMNS: List[str] = [
    "response_time",
    "availability",
    "throughput",
    "successability",
    "reliability",
    "compliance",
    "best_practices",
    "latency",
    "documentation",
]

COST_ATTRIBUTES = {"response_time", "latency"}
BENEFIT_ATTRIBUTES: List[str] = [c for c in QWS_ATTRIBUTE_COLUMNS if c not in COST_ATTRIBUTES]
CLOUD_IAAS_ATTRIBUTE_COLUMNS: List[str] = [
    "vcpu",
    "memory_gb",
    "gpu_count",
    "network_gbps",
    "storage_gb",
    "on_demand_usd_hr",
    "spot_usd_hr",
]
CLOUD_IAAS_COST_ATTRIBUTES = {"on_demand_usd_hr", "spot_usd_hr"}
CLOUD_IAAS_BENEFIT_ATTRIBUTES: List[str] = [
    c for c in CLOUD_IAAS_ATTRIBUTE_COLUMNS if c not in CLOUD_IAAS_COST_ATTRIBUTES
]
SERVICE_ID_COL = "service_id"


@dataclass
class CandidatePool:
    """Normalized [0, 1] benefit-oriented candidate pool."""

    df: pd.DataFrame
    attribute_cols: Sequence[str]
    is_synthetic_data: bool = False

    def to_numpy(self) -> np.ndarray:
        return self.df.loc[:, list(self.attribute_cols)].to_numpy(dtype=float)

    def __len__(self) -> int:
        return len(self.df)

    @property
    def index(self) -> pd.Index:
        return self.df.index


@dataclass(frozen=True)
class TaskProfile:
    key: str
    name: str
    description: str
    dominant_attributes: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class HeldOutTask:
    description: str
    nearest_profile_key: str
    note: str


class Embedder(Protocol):
    def warmup(self) -> None: ...

    def embed(self, text: str) -> np.ndarray: ...


@dataclass
class System1Proposal:
    weights: Dict[str, float]
    strategy: str
    confidence: float
    per_query_confidences: Dict[str, float]


class System1Model(Protocol):
    def predict_intent(
        self,
        task_description: str,
        attribute_cols: Sequence[str],
        tool_menu: Sequence[str],
    ) -> System1Proposal: ...


class LLMBackend(Protocol):
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict | None = None,
    ) -> Tuple[str, dict]: ...


@dataclass
class PoolPerception:
    n_candidates: int
    attribute_cols: List[str]
    variance: Dict[str, float]
    pairwise_correlation: Dict[str, float]
    conflict_score: float
    outlier_fraction: float
    missing_fraction: float
    prompt_text_override: Optional[str] = None

    def to_vector(self) -> np.ndarray:
        var_part = np.array([self.variance[c] for c in self.attribute_cols], dtype=float)
        corr_part = np.array(list(self.pairwise_correlation.values()), dtype=float)
        scalar_part = np.array(
            [
                np.log1p(self.n_candidates),
                self.conflict_score,
                self.outlier_fraction,
                self.missing_fraction,
            ],
            dtype=float,
        )
        return np.concatenate([var_part, corr_part, scalar_part])

    def to_prompt_text(self) -> str:
        if self.prompt_text_override is not None:
            return self.prompt_text_override
        var_str = ", ".join(f"{c}={v:.3f}" for c, v in self.variance.items())
        top_conflicts = sorted(self.pairwise_correlation.items(), key=lambda kv: kv[1])[:3]
        conflict_str = (
            "; ".join(f"{k.replace('|', ' vs ')}: r={v:.2f}" for k, v in top_conflicts)
            if top_conflicts
            else "none observed"
        )
        return (
            f"Candidate pool size: {self.n_candidates}\n"
            f"Per-attribute variance (0-1 scale): {var_str}\n"
            f"Most negatively-correlated attribute pairs (potential trade-offs): {conflict_str}\n"
            f"Overall conflict score: {self.conflict_score:.3f}\n"
            f"Outlier fraction: {self.outlier_fraction:.3f}\n"
            f"Missing-value fraction: {self.missing_fraction:.3f}"
        )


@dataclass
class AgentDecision:
    record_id: str
    task_description: str
    perception: PoolPerception
    weights: Dict[str, float]
    strategy: str
    justification: str
    fallback_triggered: bool
    fallback_reason: Optional[str]
    ranking: pd.Series
    latency_seconds: float
    api_calls: int
    raw_llm_text: Optional[str]
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def top(self, k: int = 1) -> pd.Index:
        return self.ranking.sort_values(ascending=False).index[:k]

    def top_service_id(self) -> object:
        return self.top(1)[0]


@dataclass
class CascadeDecision(AgentDecision):
    tier: str = "llm"
    tier1_confidence: Optional[float] = None
    routing_overhead_seconds: float = 0.0
