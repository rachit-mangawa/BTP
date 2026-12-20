"""Pool perception summary and persistent MemoryStore for Tier 2."""
from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from cascade_qos.types import CandidatePool, PoolPerception


def _outlier_row_fraction(df: pd.DataFrame, attribute_cols: Sequence[str]) -> float:
    if len(df) == 0:
        return 0.0
    sub = df[list(attribute_cols)]
    valid_cols = sub.count()[lambda s: s >= 4].index
    if len(valid_cols) == 0:
        return 0.0
    sub_valid = sub[valid_cols]
    q1 = sub_valid.quantile(0.25)
    q3 = sub_valid.quantile(0.75)
    iqr = q3 - q1
    valid_cols = iqr[iqr > 1e-12].index
    if len(valid_cols) == 0:
        return 0.0
    sub_valid = sub[valid_cols]
    lo = q1[valid_cols] - 1.5 * iqr[valid_cols]
    hi = q3[valid_cols] + 1.5 * iqr[valid_cols]
    return float(((sub_valid < lo) | (sub_valid > hi)).any(axis=1).mean())


def summarize_pool(pool: CandidatePool, missing_df: pd.DataFrame | None = None) -> PoolPerception:
    """Compute a PoolPerception summary for a candidate pool."""
    attribute_cols = list(pool.attribute_cols)
    sub = pool.df.loc[:, attribute_cols]
    variance = {c: float(sub[c].var(ddof=0)) if sub[c].notna().any() else 0.0 for c in attribute_cols}

    corr_matrix = sub.corr()
    pairwise_correlation: Dict[str, float] = {}
    for a, b in combinations(attribute_cols, 2):
        if sub[a].nunique() <= 1 or sub[b].nunique() <= 1:
            corr = 0.0
        else:
            val = corr_matrix.loc[a, b]
            corr = 0.0 if pd.isna(val) else float(val)
        pairwise_correlation[f"{a}|{b}"] = corr

    negative_corrs = [v for v in pairwise_correlation.values() if v < 0]
    conflict_score = float(np.mean([-v for v in negative_corrs])) if negative_corrs else 0.0
    outlier_fraction = _outlier_row_fraction(sub, attribute_cols)
    ref = missing_df.loc[:, attribute_cols] if missing_df is not None else sub
    missing_fraction = float(ref.isnull().mean().mean()) if len(ref) else 0.0

    return PoolPerception(
        n_candidates=len(pool.df),
        attribute_cols=attribute_cols,
        variance=variance,
        pairwise_correlation=pairwise_correlation,
        conflict_score=conflict_score,
        outlier_fraction=outlier_fraction,
        missing_fraction=missing_fraction,
    )


@dataclass
class MemoryRecord:
    record_id: str
    timestamp: str
    task_description: str
    perception_vector: List[float]
    weights: Dict[str, float]
    strategy: str
    justification: str
    fallback_triggered: bool
    fallback_reason: Optional[str]
    outcome: Optional[Dict[str, Any]] = None

    def to_json_line(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_dict(d: dict) -> "MemoryRecord":
        return MemoryRecord(**d)


def new_record_id() -> str:
    return uuid.uuid4().hex[:12]


def make_record(
    task_description: str,
    perception_vector: np.ndarray,
    weights: Dict[str, float],
    strategy: str,
    justification: str,
    fallback_triggered: bool,
    fallback_reason: Optional[str],
) -> MemoryRecord:
    return MemoryRecord(
        record_id=new_record_id(),
        timestamp=datetime.now(timezone.utc).isoformat(),
        task_description=task_description,
        perception_vector=[float(x) for x in perception_vector],
        weights=weights,
        strategy=strategy,
        justification=justification,
        fallback_triggered=fallback_triggered,
        fallback_reason=fallback_reason,
    )


def format_digest(records: Sequence[MemoryRecord]) -> str:
    if not records:
        return ""
    lines = []
    for r in records:
        top_w = sorted(r.weights.items(), key=lambda kv: kv[1], reverse=True)[:3]
        w_str = ", ".join(f"{k}:{v:.2f}" for k, v in top_w)
        out_str = f" outcome={r.outcome}" if r.outcome else ""
        lines.append(f"- task={r.task_description[:80]!r} | strategy={r.strategy} | weights=[{w_str}]{out_str}")
    return "\n".join(lines)


class MemoryStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()
        self._records: Optional[List[MemoryRecord]] = None
        self._lock = threading.Lock()

    def append(self, record: MemoryRecord) -> None:
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(record.to_json_line() + "\n")
            if self._records is not None:
                self._records.append(record)

    def load_all(self) -> List[MemoryRecord]:
        if self._records is not None:
            return self._records
        records = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(MemoryRecord.from_dict(json.loads(line)))
        self._records = records
        return records

    def record_outcome(self, record_id: str, outcome: Dict[str, Any]) -> bool:
        records = self.load_all()
        found = False
        for r in records:
            if r.record_id == record_id:
                r.outcome = outcome
                found = True
        if found:
            with open(self.path, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(r.to_json_line() + "\n")
        return found

    def nearest(self, query_vector: np.ndarray, k: int = 3, query_task: str = "") -> List[MemoryRecord]:
        records = self.load_all()
        if not records:
            return []
        fast_scored = []
        for r in records:
            v = np.array(r.perception_vector, dtype=float)
            if v.shape != query_vector.shape:
                continue
            fast_scored.append((float(np.linalg.norm(v - query_vector)), r))
        fast_scored.sort(key=lambda t: t[0])
        final_scored = []
        for dist, r in fast_scored[:50]:
            text_sim = SequenceMatcher(None, query_task, r.task_description).ratio() if query_task else 0.0
            final_scored.append((dist - text_sim * 10.0, r))
        final_scored.sort(key=lambda t: t[0])
        return [r for _, r in final_scored[:k]]
