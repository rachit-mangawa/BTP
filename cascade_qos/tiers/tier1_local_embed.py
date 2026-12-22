from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from cascade_qos.data.tasks import CLOUD_IAAS_LOOKUP_TABLE, CLOUD_IAAS_TASK_PROFILES
from cascade_qos.tiers.tier0_index import SentenceTransformerEmbedder
from cascade_qos.types import Embedder, System1Proposal

DEFAULT_CLOUD_IAAS_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    p.key: {
        "description": p.description,
        "weights": dict(CLOUD_IAAS_LOOKUP_TABLE[p.key]),
    }
    for p in CLOUD_IAAS_TASK_PROFILES
}
DEFAULT_CLOUD_IAAS_ARCHETYPES["balanced_general"] = {
    "description": "General-purpose or hybrid cloud workloads balancing compute, memory, network, storage, and hourly pricing.",
    "weights": {
        "vcpu": 0.20,
        "memory_gb": 0.20,
        "gpu_count": 0.05,
        "network_gbps": 0.15,
        "storage_gb": 0.10,
        "on_demand_usd_hr": 0.15,
        "spot_usd_hr": 0.15,
    },
}


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0.0 else v


def _align_weights(raw: Dict[str, float], attribute_cols: Sequence[str]) -> Dict[str, float]:
    w = {c: max(0.0, float(raw.get(c, 0.0))) for c in attribute_cols}
    total = sum(w.values())
    if total > 0.0:
        return {c: v / total for c, v in w.items()}
    n = len(attribute_cols)
    return {c: 1.0 / n for c in attribute_cols} if n > 0 else {}


class LocalEmbeddingTier1:
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        archetypes: Optional[Dict[str, Dict[str, Any]]] = None,
        mode: Literal["nearest", "softmax_mix"] = "nearest",
        temperature: float = 0.1,
        default_strategy: str = "weighted_sum",
        confidence_signal: Literal["max_sim", "margin"] = "max_sim",
        embedder_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        if mode not in ("nearest", "softmax_mix"):
            raise ValueError(f"mode must be 'nearest' or 'softmax_mix', got {mode!r}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if confidence_signal not in ("max_sim", "margin"):
            raise ValueError(f"confidence_signal must be 'max_sim' or 'margin', got {confidence_signal!r}")
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(embedder_model)
        self.archetypes: Dict[str, Dict[str, Any]] = archetypes if archetypes else DEFAULT_CLOUD_IAAS_ARCHETYPES
        if not self.archetypes:
            raise ValueError("archetypes must be non-empty")
        self.mode = mode
        self.temperature = float(temperature)
        self.default_strategy = default_strategy
        self.confidence_signal = confidence_signal
        self._archetype_keys: List[str] = list(self.archetypes.keys())
        self._archetype_vecs: Optional[np.ndarray] = None
        self.last_overhead_seconds: float = 0.0
        self.last_max_sim: float = 0.0
        self.last_margin: float = 0.0
        self.last_archetype: Optional[str] = None

    def _ensure_archetype_vecs(self) -> np.ndarray:
        if self._archetype_vecs is None:
            vecs = [
                _l2_normalize(self.embedder.embed(str(self.archetypes[k].get("description", k))))
                for k in self._archetype_keys
            ]
            self._archetype_vecs = np.vstack(vecs)
        return self._archetype_vecs

    def warmup(self) -> None:
        if hasattr(self.embedder, "warmup"):
            self.embedder.warmup()
        self._ensure_archetype_vecs()

    def score_archetypes(self, task_description: str) -> Tuple[List[Tuple[str, float]], float, float]:
        mat = self._ensure_archetype_vecs()
        q = _l2_normalize(self.embedder.embed(task_description))
        sims = mat @ q
        order = np.argsort(-sims)
        ranked = [(self._archetype_keys[int(i)], float(sims[int(i)])) for i in order]
        max_sim = ranked[0][1]
        margin = ranked[0][1] - ranked[1][1] if len(ranked) >= 2 else ranked[0][1]
        return ranked, max_sim, margin

    def predict_intent(
        self,
        task_description: str,
        attribute_cols: Sequence[str],
        tool_menu: Sequence[str],
    ) -> System1Proposal:
        ranked, max_sim, margin = self.score_archetypes(task_description)
        self.last_max_sim = max_sim
        self.last_margin = margin
        self.last_archetype = ranked[0][0]

        if self.mode == "nearest":
            raw_w = dict(self.archetypes[ranked[0][0]].get("weights", {}))
            weights = _align_weights(raw_w, attribute_cols)
        else:
            sim_arr = np.array([s for _, s in ranked], dtype=np.float64)
            scaled = (sim_arr - np.max(sim_arr)) / self.temperature
            probs = np.exp(scaled)
            probs /= np.sum(probs)
            mixed: Dict[str, float] = {c: 0.0 for c in attribute_cols}
            for (key, _), p in zip(ranked, probs):
                w_k = _align_weights(dict(self.archetypes[key].get("weights", {})), attribute_cols)
                for c in attribute_cols:
                    mixed[c] += float(p) * w_k[c]
            weights = _align_weights(mixed, attribute_cols)

        strategy = self.default_strategy if self.default_strategy in tool_menu else (tool_menu[0] if tool_menu else "weighted_sum")
        conf = max_sim if self.confidence_signal == "max_sim" else margin
        return System1Proposal(
            weights=weights,
            strategy=strategy,
            confidence=float(conf),
            per_query_confidences={"max_sim": float(max_sim), "margin": float(margin)},
        )
