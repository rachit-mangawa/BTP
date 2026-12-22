"""Deterministic dry-run stubs for experiment CLI smoke tests."""
from __future__ import annotations

import numpy as np

from cascade_qos.types import System1Proposal


class DryRunEmbedder:
    def warmup(self) -> None:
        pass

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(16, dtype=np.float32)
        for ch in text.encode("utf-8"):
            vec[ch % 16] += 1.0
        return vec


class DryRunSystem1:
    def __init__(self, confidence: float = 0.40) -> None:
        self.confidence = confidence

    def predict_intent(self, task_description, attribute_cols, tool_menu) -> System1Proposal:
        n = len(attribute_cols)
        return System1Proposal(
            weights={c: 1.0 / n for c in attribute_cols},
            strategy="topsis",
            confidence=self.confidence,
            per_query_confidences={c: self.confidence for c in attribute_cols},
        )
