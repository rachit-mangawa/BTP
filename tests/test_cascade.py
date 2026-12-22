from __future__ import annotations

import json

import pandas as pd
import pytest

from cascade_qos.data.preprocessing import sample_candidate_pool
from cascade_qos.tiers.cascade import CascadeController, compute_pool_perception
from cascade_qos.tiers.tier0_index import SemanticIndex
from cascade_qos.tiers.tier1_supervised import NonDecoupledLLMCascade, SupervisedWeightRegressor
from cascade_qos.tiers.backends import MockBackend
from cascade_qos.tiers.reasoners import AgentController, ClassificationReasoner, DirectWeightReasoner
from cascade_qos.tiers.validation import DEFAULT_TOOL_MENU
from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, QWS_ATTRIBUTE_COLUMNS, CandidatePool
from test_tiers import _FakeEmbedder, _FakeSystem1


def test_agent_controller_and_cascade_edge_cases(tmp_path, synthetic_qws_normalized):
    pool = CandidatePool(sample_candidate_pool(synthetic_qws_normalized, n=20, seed=1), QWS_ATTRIBUTE_COLUMNS)
    w = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}

    # Garbage response -> fallback + use_memory=False does not write memory + use_cache=False hits backend twice
    garbage_backend = MockBackend(fixed_response="not json")
    agent_g = AgentController(garbage_backend, QWS_ATTRIBUTE_COLUMNS, tmp_path / "mg.jsonl", reasoning_strategy=DirectWeightReasoner())
    d_g = agent_g.decide("streaming", pool, strategy_override="topsis", use_memory=False, use_cache=False)
    assert d_g.fallback_triggered
    assert d_g.strategy == "topsis"
    assert len(agent_g.memory.load_all()) == 0
    agent_g.decide("streaming", pool, use_memory=False, use_cache=False)
    assert garbage_backend._call_count == 2

    with pytest.raises(ValueError, match="ACTION_DISPATCH"):
        agent_g.decide("streaming", pool, strategy_override="invalid_strat")

    # Cascade: warmup, Tier 2 -> Tier 0 hit, Tier 1 -> optional write_back_tier1=False, Tier 1 degenerate -> Tier 2
    backend = MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "topsis", "justification": "llm"}))
    agent = AgentController(backend, QWS_ATTRIBUTE_COLUMNS, tmp_path / "m.jsonl", reasoning_strategy=DirectWeightReasoner())

    idx = SemanticIndex(tmp_path / "idx1.db", _FakeEmbedder())
    sys1_low = _FakeSystem1(confidence=0.30)
    cas = CascadeController(agent, idx, sys1_low, similarity_threshold=0.85, confidence_threshold=0.70)
    cas.warmup(pool)
    assert idx.embedder.warmed and sys1_low.warmed

    d1 = cas.decide("streaming video delivery", pool)
    assert d1.tier == "llm" and d1.api_calls == 1
    d2 = cas.decide("streaming video delivery", pool, strategy_override="weighted_sum")
    assert d2.tier == "index" and d2.api_calls == 0 and d2.strategy == "weighted_sum"

    # write_back_tier1=False keeps Tier 0 empty after Tier 1 hit
    idx2 = SemanticIndex(tmp_path / "idx2.db", _FakeEmbedder())
    sys1_high = _FakeSystem1(confidence=0.90)
    cas2 = CascadeController(agent, idx2, sys1_high, similarity_threshold=0.85, confidence_threshold=0.70, write_back_tier1=False)
    d3 = cas2.decide("banking payments", pool)
    assert d3.tier == "laya"
    assert idx2.query("banking payments", similarity_threshold=0.85) is None

    # Tier 1 degenerate weights -> validation fails -> escalates to Tier 2
    degen_w = {c: (0.95 if c == "throughput" else 0.05 / 8) for c in QWS_ATTRIBUTE_COLUMNS}
    cas3 = CascadeController(agent, SemanticIndex(tmp_path / "idx3.db", _FakeEmbedder()), _FakeSystem1(confidence=0.95, weights=degen_w))
    assert cas3.decide("degenerate test", pool).tier == "llm"

    # ClassificationReasoner with unknown category falls back to global uniform weights
    cls_agent = AgentController(
        MockBackend(fixed_response=json.dumps({"category": "unknown_cat", "strategy": "topsis", "justification": "ok"})),
        QWS_ATTRIBUTE_COLUMNS,
        tmp_path / "m2.jsonl",
        reasoning_strategy=ClassificationReasoner(),
    )
    assert cls_agent.decide("streaming", pool).strategy == "topsis"


def test_tier0_hit_does_not_duplicate_index_rows_and_ollama_env(tmp_path, monkeypatch, synthetic_qws_normalized):
    import sqlite3
    from cascade_qos.tiers.backends import OllamaBackend

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435/")
    assert OllamaBackend().host == "http://127.0.0.1:11435"

    pool = CandidatePool(sample_candidate_pool(synthetic_qws_normalized, n=20, seed=1), QWS_ATTRIBUTE_COLUMNS)
    w = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}
    backend = MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "topsis", "justification": "llm"}))
    mem_dir = tmp_path / "lazy_cache"
    agent = AgentController(backend, QWS_ATTRIBUTE_COLUMNS, mem_dir / "mem.jsonl", reasoning_strategy=DirectWeightReasoner())
    idx_db = tmp_path / "tier0.db"
    cas = CascadeController(agent, SemanticIndex(idx_db, _FakeEmbedder()), _FakeSystem1(confidence=0.30))

    assert cas.decide("streaming video", pool).tier == "llm"
    for _ in range(4):
        assert cas.decide("streaming video", pool).tier == "index"

    assert not (mem_dir / "llm_cache.db").exists()
    conn = sqlite3.connect(idx_db)
    try:
        row_count = conn.execute("SELECT COUNT(*) FROM intent_index").fetchone()[0]
    finally:
        conn.close()
    assert row_count == 1


def test_cascade_separate_escalation_and_write_back_gates(tmp_path):
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    w = {c: 1.0 / len(attrs) for c in attrs}
    pool = CandidatePool(pd.DataFrame([{c: 0.5 for c in attrs}], index=["s0"]), attrs)
    agent = AgentController(
        MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "weighted_sum", "justification": "llm"})),
        attrs,
        tmp_path / "mem.jsonl",
        reasoning_strategy=DirectWeightReasoner(),
    )

    idx_mid = SemanticIndex(tmp_path / "idx_mid.db", _FakeEmbedder())
    cas_mid = CascadeController(
        agent,
        idx_mid,
        _FakeSystem1(confidence=0.75, weights=w),
        similarity_threshold=0.85,
        confidence_threshold=0.70,
        write_back_confidence_threshold=0.85,
    )
    d_mid = cas_mid.decide("compute workload", pool)
    assert d_mid.tier == "laya"
    assert idx_mid.query("compute workload", similarity_threshold=0.85) is None

    idx_hi = SemanticIndex(tmp_path / "idx_hi.db", _FakeEmbedder())
    cas_hi = CascadeController(
        agent,
        idx_hi,
        _FakeSystem1(confidence=0.90, weights=w),
        similarity_threshold=0.85,
        confidence_threshold=0.70,
        write_back_confidence_threshold=0.85,
    )
    d_hi = cas_hi.decide("compute workload", pool)
    assert d_hi.tier == "laya"
    assert idx_hi.query("compute workload", similarity_threshold=0.85) is not None


def test_paraphrase_seeding_respects_allow_t2_wb(tmp_path):
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    w = {c: 1.0 / len(attrs) for c in attrs}
    pool = CandidatePool(pd.DataFrame([{c: 0.5 for c in attrs}], index=["s0"]), attrs)
    agent = AgentController(
        MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "weighted_sum", "justification": "llm"})),
        attrs,
        tmp_path / "mem.jsonl",
        reasoning_strategy=DirectWeightReasoner(),
    )
    idx = SemanticIndex(tmp_path / "para_idx.db", _FakeEmbedder())
    cas = CascadeController(
        agent,
        idx,
        _FakeSystem1(confidence=0.1, weights=w),
        similarity_threshold=0.85,
        confidence_threshold=0.70,
        write_back_tier1=True,
        write_back_confidence_threshold=0.80,
        allow_tier2_write_back=False,
    )
    dec = cas.decide_with_caches("exact seeding query", pool, allow_write_back=True)
    assert dec.tier == "llm"
    assert idx.query("exact seeding query", similarity_threshold=0.85) is None


def test_compute_pool_perception_and_mcdm_routing(tmp_path):
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    w = {c: 1.0 / len(attrs) for c in attrs}
    agent = AgentController(
        MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "weighted_sum", "justification": "llm"})),
        attrs,
        tmp_path / "mem_route.jsonl",
        reasoning_strategy=DirectWeightReasoner(),
    )
    cas = CascadeController(
        agent,
        SemanticIndex(tmp_path / "route_idx.db", _FakeEmbedder()),
        _FakeSystem1(confidence=0.95, weights=w, strategy="weighted_sum"),
        similarity_threshold=0.85,
        confidence_threshold=0.70,
        allow_tier2_write_back=False,
    )

    # 1. High outlier_fraction (>= 0.15) + low conflict_score (< 0.35) -> pinned to "topsis"
    rows_topsis = [{c: 0.5 + 0.01 * (i % 3) for c in attrs} for i in range(10)]
    for _ in range(3):
        rows_topsis.append({c: 0.99 for c in attrs})
    topsis_pool = CandidatePool(pd.DataFrame(rows_topsis, index=[f"t{i}" for i in range(len(rows_topsis))]), attrs)

    perc_topsis = compute_pool_perception(topsis_pool)
    assert perc_topsis.outlier_fraction >= 0.15
    assert perc_topsis.conflict_score < 0.35

    dec_topsis = cas.decide_with_caches("general compute workload", topsis_pool, strategy_override=None)
    assert dec_topsis.perception.outlier_fraction >= 0.15
    assert dec_topsis.strategy == "topsis"

    # 2. High outlier_fraction (>= 0.15) + high conflict_score (>= 0.35) -> pinned to "skyline_then_topsis"
    rows_sky = [
        {c: (0.5 + 0.01 * (i % 3) if k % 2 == 0 else 0.5 - 0.01 * (i % 3)) for k, c in enumerate(attrs)}
        for i in range(10)
    ]
    for _ in range(3):
        rows_sky.append({c: (0.99 if k % 2 == 0 else 0.01) for k, c in enumerate(attrs)})
    sky_pool = CandidatePool(pd.DataFrame(rows_sky, index=[f"s{i}" for i in range(len(rows_sky))]), attrs)

    perc_sky = compute_pool_perception(sky_pool)
    assert perc_sky.outlier_fraction >= 0.15
    assert perc_sky.conflict_score >= 0.35

    dec_sky = cas.decide_with_caches("general compute workload", sky_pool, strategy_override=None)
    assert dec_sky.perception.outlier_fraction >= 0.15
    assert dec_sky.strategy == "skyline_then_topsis"

    dec_override = cas.decide_with_caches("general compute workload", sky_pool, strategy_override="weighted_sum")
    assert dec_override.strategy == "weighted_sum"


def test_supervised_regressor_outputs_simplex_weights():
    for mtype in ("ridge", "mlp"):
        reg = SupervisedWeightRegressor(
            embedder=_FakeEmbedder(dim=16),
            model_type=mtype,
        )
        weights, conf = reg.predict("High-vCPU compute cluster for C++ compilation")
        assert set(weights.keys()) == set(CLOUD_IAAS_ATTRIBUTE_COLUMNS)
        assert all(v >= 0.0 for v in weights.values())
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
        assert 0.0 <= conf <= 1.0

        prop = reg.predict_intent(
            "High-vCPU compute cluster for C++ compilation",
            CLOUD_IAAS_ATTRIBUTE_COLUMNS,
            DEFAULT_TOOL_MENU,
        )
        assert set(prop.weights.keys()) == set(CLOUD_IAAS_ATTRIBUTE_COLUMNS)
        assert sum(prop.weights.values()) == pytest.approx(1.0, abs=1e-6)


def test_non_decoupled_llm_cascade_validation_and_escalation():
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    w = {c: 1.0 / len(attrs) for c in attrs}
    pool = CandidatePool(pd.DataFrame([{c: 0.5 for c in attrs}], index=["s0"]), attrs)

    class _CountingMockBackend:
        def __init__(self, responses):
            self.responses = list(responses)
            self.calls = 0

        def complete(self, system_prompt, user_prompt, json_schema=None):
            idx = min(self.calls, len(self.responses) - 1)
            self.calls += 1
            return self.responses[idx], {"prompt_tokens": 100, "completion_tokens": 40}

    # 1. High-confidence valid small -> no escalation
    small_hi = _CountingMockBackend([
        json.dumps({"weights": w, "strategy": "weighted_sum", "justification": "ok", "confidence": 0.90})
    ])
    large_unused = _CountingMockBackend([
        json.dumps({"weights": w, "strategy": "weighted_sum", "justification": "large", "confidence": 0.95})
    ])
    casc_hi = NonDecoupledLLMCascade(
        small_backend=small_hi,
        large_backend=large_unused,
        attribute_cols=attrs,
        confidence_threshold=0.70,
        max_parse_retries=1,
    )
    res_hi = casc_hi.decide("balanced workload", pool, strategy_override="weighted_sum")
    assert not res_hi.escalated
    assert res_hi.tier == "small_llm"
    assert not res_hi.fallback_triggered
    assert small_hi.calls == 1
    assert large_unused.calls == 0
    assert res_hi.latency_seconds >= 0.0
    assert sum(res_hi.weights.values()) == pytest.approx(1.0, abs=1e-6)

    # 1b. Repeated identical query on a different pool hits memoization cache without re-calling backends
    pool2 = CandidatePool(pd.DataFrame([{c: 0.4 for c in attrs}, {c: 0.8 for c in attrs}], index=["a0", "a1"]), attrs)
    res_hi_cached = casc_hi.decide("balanced workload", pool2, strategy_override="weighted_sum")
    assert small_hi.calls == 1
    assert large_unused.calls == 0
    assert res_hi_cached.prompt_tokens == res_hi.prompt_tokens
    assert res_hi_cached.completion_tokens == res_hi.completion_tokens
    assert res_hi_cached.latency_seconds == res_hi.latency_seconds
    assert list(res_hi_cached.ranking.sort_values(ascending=False).index) == ["a1", "a0"]

    # 2. Low-confidence valid small -> escalates to large
    small_lo = _CountingMockBackend([
        json.dumps({"weights": w, "strategy": "weighted_sum", "justification": "unsure", "confidence": 0.40})
    ])
    large_ok = _CountingMockBackend([
        json.dumps({"weights": w, "strategy": "weighted_sum", "justification": "large_ok", "confidence": 0.95})
    ])
    casc_lo = NonDecoupledLLMCascade(
        small_backend=small_lo,
        large_backend=large_ok,
        attribute_cols=attrs,
        confidence_threshold=0.70,
        max_parse_retries=1,
    )
    res_lo = casc_lo.decide("hard workload", pool, strategy_override="weighted_sum")
    assert res_lo.escalated
    assert res_lo.tier == "large_llm"
    assert not res_lo.fallback_triggered
    assert small_lo.calls == 1
    assert large_ok.calls == 1

    # 3. Invalid/degenerate small across retries -> escalates to large; if large also invalid -> fallback
    degen_w = {c: (0.99 if c == "vcpu" else 0.01 / (len(attrs) - 1)) for c in attrs}
    small_bad = _CountingMockBackend([
        "not json",
        json.dumps({"weights": degen_w, "strategy": "weighted_sum", "justification": "degen", "confidence": 0.95}),
    ])
    large_bad = _CountingMockBackend([
        json.dumps({"weights": {"unknown_col": 1.0}, "strategy": "weighted_sum", "justification": "bad"}),
        json.dumps({"weights": degen_w, "strategy": "weighted_sum", "justification": "degen"}),
    ])
    casc_fb = NonDecoupledLLMCascade(
        small_backend=small_bad,
        large_backend=large_bad,
        attribute_cols=attrs,
        confidence_threshold=0.70,
        max_parse_retries=1,
    )
    res_fb = casc_fb.decide("compute heavy workload", pool, strategy_override="weighted_sum")
    assert res_fb.escalated
    assert res_fb.tier == "large_llm"
    assert res_fb.fallback_triggered
    assert small_bad.calls == 2  # 1 + max_parse_retries=1
    assert large_bad.calls == 2  # 1 + max_parse_retries=1
    assert set(res_fb.weights.keys()) == set(attrs)
    assert sum(res_fb.weights.values()) == pytest.approx(1.0, abs=1e-6)

    # 3b. Negative max_parse_retries safely clamps to 0 retries (1 call per stage via range(1 + 0))
    small_neg = _CountingMockBackend(["not json"])
    large_neg = _CountingMockBackend(["not json"])
    casc_neg = NonDecoupledLLMCascade(
        small_backend=small_neg,
        large_backend=large_neg,
        attribute_cols=attrs,
        confidence_threshold=0.70,
        max_parse_retries=-1,
    )
    assert casc_neg.max_parse_retries == 0
    res_neg = casc_neg.decide("negative retry test", pool, strategy_override="weighted_sum")
    assert res_neg.fallback_triggered
    assert small_neg.calls == 1
    assert large_neg.calls == 1

    # 4. Rate-limiter pacing overhead (last_overhead_seconds) is subtracted from latency_seconds
    class _OverheadMockBackend:
        def __init__(self, response: str, overhead_s: float) -> None:
            self.response = response
            self.last_overhead_seconds = 0.0
            self._overhead_s = overhead_s

        def complete(self, system_prompt, user_prompt, json_schema=None):
            import time as _time
            _time.sleep(self._overhead_s)
            self.last_overhead_seconds = self._overhead_s
            return self.response, {"prompt_tokens": 50, "completion_tokens": 20}

    small_ov = _OverheadMockBackend(
        json.dumps({"weights": w, "strategy": "weighted_sum", "justification": "ov", "confidence": 0.90}),
        overhead_s=0.05,
    )
    casc_ov = NonDecoupledLLMCascade(
        small_backend=small_ov,
        large_backend=large_unused,
        attribute_cols=attrs,
        confidence_threshold=0.70,
        use_cache=False,
    )
    res_ov = casc_ov.decide("overhead test", pool, strategy_override=None)
    assert res_ov.latency_seconds < 0.04
