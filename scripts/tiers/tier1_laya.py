"""Tier 1: Laya System 1 decision model with batched 10-query call and confidence gating."""
from __future__ import annotations

from typing import Any, Dict, Literal, Sequence

from scripts.types import System1Proposal

ATTRIBUTE_DESCRIPTIONS: Dict[str, str] = {
    "response_time": "total time to respond to a request (speed / responsiveness)",
    "availability": "percentage of time the service is up and reachable (uptime)",
    "throughput": "number of requests or data volume processed per second (capacity)",
    "successability": "rate at which invoked requests succeed without failing",
    "reliability": "ratio of error-free messages to total messages (fault tolerance)",
    "compliance": "adherence to industry standards, security, and regulatory rules",
    "best_practices": "adherence to WS-I interoperability and engineering best practices",
    "latency": "network round-trip delay before first byte arrives",
    "documentation": "completeness and clarity of service documentation and WSDL",
}

STRATEGY_CRITERIA: Dict[str, str] = {
    "weighted_sum": "linear weighted average; best when tradeoffs are smooth and compensatory",
    "topsis": "distance to ideal/anti-ideal; best when avoiding extreme weaknesses on any attribute",
    "skyline_then_topsis": "Pareto frontier filter then TOPSIS; best when pruning dominated candidates first",
}


class LayaDecisionModel:
    """Wrapper around convaiinnovations/laya (laya==0.5.10)."""

    def __init__(
        self,
        model_id: str = "convaiinnovations/laya",
        confidence_agg: Literal["min", "mean"] = "mean",
        device: str | None = None,
    ) -> None:
        if confidence_agg not in ("min", "mean"):
            raise ValueError(f"confidence_agg must be 'min' or 'mean', got {confidence_agg!r}")
        self.model_id = model_id
        self.mode = "score"
        self.confidence_agg = confidence_agg
        self.device = device
        self._agent = None

    def _get_agent(self):
        if self._agent is None:
            import laya

            self._agent = laya.load(self.model_id, device=self.device)
        return self._agent

    def warmup(self) -> None:
        self._get_agent()

    @staticmethod
    def _extract_confidence(ans: Dict[str, Any]) -> float:
        if "answer_confidence" in ans and ans["answer_confidence"] is not None:
            return float(ans["answer_confidence"])
        probs = ans.get("probabilities")
        if isinstance(probs, dict) and probs:
            return float(max(probs.values()))
        if isinstance(probs, (list, tuple)) and probs:
            return float(max(probs))
        if "confidence" in ans and ans["confidence"] is not None:
            return float(ans["confidence"])
        return 1.0

    def predict_intent(
        self,
        task_description: str,
        attribute_cols: Sequence[str],
        tool_menu: Sequence[str],
    ) -> System1Proposal:
        score_criteria = [
            "0 - negligible importance",
            "1 - low importance",
            "2 - moderate importance",
            "3 - high importance",
            "4 - critical priority",
        ]
        questions: Dict[str, Dict[str, Any]] = {}
        for col in attribute_cols:
            desc = ATTRIBUTE_DESCRIPTIONS.get(col, col.replace("_", " "))
            questions[f"weight_{col}"] = {
                "type": "score",
                "instructions": f"Rate how important {col} ({desc}) is for this task.",
                "criteria": score_criteria,
            }
        questions["strategy"] = {
            "type": "choice",
            "instructions": "Select the best deterministic MCDM ranking strategy.",
            "criteria": {s: STRATEGY_CRITERIA.get(s, s) for s in tool_menu},
        }

        result = self._get_agent().predict({"task": task_description}, questions)
        answers = result.get("answers", {})

        raw_weights: Dict[str, float] = {}
        per_query_conf: Dict[str, float] = {}
        for col in attribute_cols:
            q_key = f"weight_{col}"
            ans = answers.get(q_key, {})
            raw_weights[col] = max(0.0, float(ans.get("score", 0.0)))
            per_query_conf[q_key] = self._extract_confidence(ans)

        total = sum(raw_weights.values())
        if total > 0.0:
            weights = {k: v / total for k, v in raw_weights.items()}
        else:
            n = len(attribute_cols)
            weights = {k: 1.0 / n for k in attribute_cols} if n > 0 else {}

        strat_ans = answers.get("strategy", {})
        strategy = str(strat_ans.get("choice", tool_menu[0] if tool_menu else "topsis"))
        per_query_conf["strategy"] = self._extract_confidence(strat_ans)

        confs = list(per_query_conf.values())
        if not confs:
            agg_conf = 0.0
        elif self.confidence_agg == "min":
            agg_conf = float(min(confs))
        else:
            agg_conf = float(sum(confs) / len(confs))

        return System1Proposal(
            weights=weights,
            strategy=strategy,
            confidence=agg_conf,
            per_query_confidences=per_query_conf,
        )
