from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel
from cascade_qos.types import System1Proposal


@dataclass(frozen=True)
class CachedTier1Response:
    weights: Dict[str, float]
    strategy: str
    confidence: float
    per_query_confidences: Dict[str, float]
    latency_ms: float
    cache_hit: bool


def schema_hash(archetypes: Dict[str, Dict[str, Any]], attribute_cols: Sequence[str]) -> str:
    payload = json.dumps(
        {"archetypes": archetypes, "attributes": list(attribute_cols)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class Tier1DecisionCache:
    def __init__(self, cache_path: Path | str) -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (rec["model"], rec["mode"], rec["schema_hash"], rec["task_description"])
                self._entries[key] = rec

    def predict(
        self,
        model: GeminiDecisionModel,
        task_description: str,
        attribute_cols: Sequence[str],
        tool_menu: Sequence[str],
        s_hash: str,
    ) -> CachedTier1Response:
        key = (model.model_id, model.mode, s_hash, task_description)
        cached = self._entries.get(key)
        if cached is not None:
            return CachedTier1Response(
                weights=dict(cached["weights"]),
                strategy=str(cached["strategy"]),
                confidence=float(cached["confidence"]),
                per_query_confidences=dict(cached.get("per_query_confidences", {})),
                latency_ms=float(cached["latency_ms"]),
                cache_hit=True,
            )

        t0 = time.perf_counter()
        prop: System1Proposal = model.predict_intent(task_description, attribute_cols, tool_menu)
        overhead_s = float(getattr(model, "last_overhead_seconds", 0.0))
        latency_ms = max(0.0, ((time.perf_counter() - t0) - overhead_s) * 1000.0)
        rec = {
            "model": model.model_id,
            "mode": model.mode,
            "schema_hash": s_hash,
            "task_description": task_description,
            "weights": dict(prop.weights),
            "strategy": prop.strategy,
            "confidence": float(prop.confidence),
            "per_query_confidences": dict(prop.per_query_confidences),
            "latency_ms": float(latency_ms),
        }
        self._entries[key] = rec
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return CachedTier1Response(
            weights=dict(prop.weights),
            strategy=prop.strategy,
            confidence=float(prop.confidence),
            per_query_confidences=dict(prop.per_query_confidences),
            latency_ms=float(latency_ms),
            cache_hit=False,
        )
