"""SQLite and JSONL response caches for Tier 2 LLM calls."""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from cascade_qos.types import CandidatePool

if TYPE_CHECKING:
    from cascade_qos.tiers.reasoners import AgentController


class SQLiteCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        conn = sqlite3.connect(self.path)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, val TEXT)")
        finally:
            conn.close()

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            conn = sqlite3.connect(self.path)
            try:
                row = conn.execute("SELECT val FROM cache WHERE key = ?", (key,)).fetchone()
                return json.loads(row[0]) if row else None
            finally:
                conn.close()

    def set(self, key: str, val: dict) -> None:
        with self._lock:
            conn = sqlite3.connect(self.path)
            try:
                conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(val)))
                conn.commit()
            finally:
                conn.close()


@dataclass(frozen=True)
class CachedTier2Response:
    weights: Dict[str, float]
    strategy: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    fallback_triggered: bool
    cache_hit: bool


class Tier2LLMCache:
    def __init__(self, cache_path: Path | str = "results/cache/tier2_llm_cache.jsonl") -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[Tuple[str, str, str, str, str, float], Dict[str, Any]] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = (
                    str(rec["provider"]),
                    str(rec["model"]),
                    str(rec["reasoner_mode"]),
                    str(rec["schema_hash"]),
                    str(rec["task_description"]),
                    round(float(rec["temperature"]), 4),
                )
                self._entries[key] = rec

    def predict(
        self,
        agent_ctrl: AgentController,
        task_description: str,
        candidate_pool: CandidatePool,
        provider: str,
        model: str,
        reasoner_mode: str,
        s_hash: str,
        temperature: float,
        strategy_override: Optional[str] = "weighted_sum",
        tier1_proposal: Optional[Tuple[str, float]] = None,
    ) -> CachedTier2Response:
        temp_key = round(float(temperature), 4)
        prop_tag = f"{tier1_proposal[0]}:{tier1_proposal[1]:.3f}" if tier1_proposal else ""
        key = (provider, model, f"{reasoner_mode}:{prop_tag}", s_hash, task_description, temp_key)
        cached = self._entries.get(key)
        if cached is not None:
            return CachedTier2Response(
                weights=dict(cached["weights"]),
                strategy=str(cached["strategy"]),
                latency_ms=float(cached["latency_ms"]),
                input_tokens=int(cached["input_tokens"]),
                output_tokens=int(cached["output_tokens"]),
                fallback_triggered=bool(cached.get("fallback_triggered", False)),
                cache_hit=True,
            )

        dec = agent_ctrl.decide(
            task_description,
            candidate_pool,
            strategy_override=strategy_override,
            use_memory=False,
            use_cache=False,
            tier1_proposal=tier1_proposal,
        )
        latency_ms = float(dec.latency_seconds * 1000.0)
        rec = {
            "provider": provider,
            "model": model,
            "reasoner_mode": f"{reasoner_mode}:{prop_tag}",
            "schema_hash": s_hash,
            "task_description": task_description,
            "temperature": temp_key,
            "weights": dict(dec.weights),
            "strategy": dec.strategy,
            "latency_ms": latency_ms,
            "input_tokens": int(dec.prompt_tokens),
            "output_tokens": int(dec.completion_tokens),
            "fallback_triggered": bool(dec.fallback_triggered),
        }
        self._entries[key] = rec
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return CachedTier2Response(
            weights=dict(dec.weights),
            strategy=dec.strategy,
            latency_ms=latency_ms,
            input_tokens=int(dec.prompt_tokens),
            output_tokens=int(dec.completion_tokens),
            fallback_triggered=bool(dec.fallback_triggered),
            cache_hit=False,
        )
