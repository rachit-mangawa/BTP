"""Tier 0: SQLite cosine semantic index with SentenceTransformer embeddings."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from scripts.types import Embedder


class SentenceTransformerEmbedder:
    """MiniLM embedder with lazy loading and L2 normalization."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or None
            kwargs = {"token": hf_token} if hf_token else {}
            self._model = SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def warmup(self) -> None:
        self._get_model()

    def embed(self, text: str) -> np.ndarray:
        vec = np.asarray(self._get_model().encode(text), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec


@dataclass
class IndexHit:
    weights: Dict[str, float]
    strategy: str
    similarity: float
    task_text: str


class SemanticIndex:
    """Thread-safe SQLite-backed cosine similarity cache for task intents."""

    def __init__(self, db_path: Path | str, embedder: Embedder) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._lock = threading.Lock()
        self._current_step = 0
        self._rows_cache: Optional[List[tuple[str, np.ndarray, Dict[str, float], str]]] = None
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS intent_index ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "task_text TEXT NOT NULL, "
                "embedding BLOB NOT NULL, "
                "weights_json TEXT NOT NULL, "
                "strategy TEXT NOT NULL, "
                "created_step INTEGER NOT NULL DEFAULT 0)"
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(intent_index)").fetchall()}
            if "created_step" not in cols:
                conn.execute("ALTER TABLE intent_index ADD COLUMN created_step INTEGER NOT NULL DEFAULT 0")
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0.0 else v

    def add(
        self,
        task_text: str,
        weights: Dict[str, float],
        strategy: str,
        created_step: Optional[int] = None,
    ) -> None:
        vec = self._normalize(self.embedder.embed(task_text))
        blob = vec.tobytes()
        w_json = json.dumps(weights)
        with self._lock:
            step = self._current_step if created_step is None else int(created_step)
            conn = sqlite3.connect(self.db_path)
            try:
                conn.execute(
                    "INSERT INTO intent_index (task_text, embedding, weights_json, strategy, created_step) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (task_text, blob, w_json, strategy, step),
                )
                conn.commit()
                if self._rows_cache is not None:
                    self._rows_cache.append((task_text, vec, dict(weights), strategy))
            finally:
                conn.close()

    def size(self) -> int:
        """Return the number of active rows in the semantic index."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                row = conn.execute("SELECT COUNT(*) FROM intent_index").fetchone()
                return int(row[0]) if row else 0
            finally:
                conn.close()

    def evict_oldest_and_expired(self, current_step: int, max_entries: int, ttl_steps: int) -> int:
        """Evict rows with ``created_step <= current_step - ttl_steps`` and trim oldest rows above ``max_entries``."""
        with self._lock:
            self._current_step = int(current_step)
            cutoff = int(current_step) - int(ttl_steps)
            conn = sqlite3.connect(self.db_path)
            try:
                cur = conn.execute("DELETE FROM intent_index WHERE created_step <= ?", (cutoff,))
                evicted = int(cur.rowcount or 0)
                if max_entries >= 0:
                    row = conn.execute("SELECT COUNT(*) FROM intent_index").fetchone()
                    remaining = int(row[0]) if row else 0
                    if remaining > max_entries:
                        excess = remaining - int(max_entries)
                        cur = conn.execute(
                            "DELETE FROM intent_index WHERE id IN ("
                            "SELECT id FROM intent_index ORDER BY created_step ASC, id ASC LIMIT ?"
                            ")",
                            (excess,),
                        )
                        evicted += int(cur.rowcount or 0)
                conn.commit()
                self._rows_cache = None
                return evicted
            finally:
                conn.close()

    def query(
        self,
        task_text: str,
        similarity_threshold: float = 0.85,
        expected_attributes: Optional[Sequence[str]] = None,
    ) -> Optional[IndexHit]:
        q_vec = self._normalize(self.embedder.embed(task_text))
        with self._lock:
            if self._rows_cache is None:
                conn = sqlite3.connect(self.db_path)
                try:
                    raw_rows = conn.execute(
                        "SELECT task_text, embedding, weights_json, strategy FROM intent_index"
                    ).fetchall()
                finally:
                    conn.close()
                self._rows_cache = [
                    (t, np.frombuffer(b, dtype=np.float32).copy(), json.loads(wj), s)
                    for t, b, wj, s in raw_rows
                ]
            rows = list(self._rows_cache)

        expected_set = set(expected_attributes) if expected_attributes is not None else None
        best_hit: Optional[IndexHit] = None
        best_sim = -1.0
        for stored_text, emb, weights, strategy in rows:
            if emb.shape != q_vec.shape:
                continue
            if expected_set is not None and set(weights.keys()) != expected_set:
                continue
            sim = float(np.dot(q_vec, emb))
            if sim > best_sim:
                best_sim = sim
                best_hit = IndexHit(
                    weights=weights,
                    strategy=strategy,
                    similarity=sim,
                    task_text=stored_text,
                )

        if best_hit is not None and best_sim >= similarity_threshold:
            return best_hit
        return None


class ExactHashIndex:
    def __init__(self) -> None:
        self._entries: Dict[str, tuple[str, Dict[str, float], str]] = {}

    @staticmethod
    def _normalize_key(task_text: str) -> str:
        return " ".join(task_text.lower().split())

    def add(self, task_text: str, weights: Dict[str, float], strategy: str) -> None:
        key = self._normalize_key(task_text)
        self._entries[key] = (task_text, dict(weights), strategy)

    def query(
        self,
        task_text: str,
        similarity_threshold: float = 0.85,
        expected_attributes: Optional[Sequence[str]] = None,
    ) -> Optional[IndexHit]:
        key = self._normalize_key(task_text)
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_text, weights, strategy = entry
        if expected_attributes is not None and set(weights.keys()) != set(expected_attributes):
            return None
        return IndexHit(
            weights=dict(weights),
            strategy=strategy,
            similarity=1.0,
            task_text=stored_text,
        )
