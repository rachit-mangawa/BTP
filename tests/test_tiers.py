from __future__ import annotations

import json

import numpy as np
import pytest

from cascade_qos.data.preprocessing import sample_candidate_pool
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.tier0_index import SemanticIndex
from cascade_qos.tiers.tier1_laya import LayaDecisionModel
from cascade_qos.tiers.tier2_llm import (
    AgentController,
    ClassificationReasoner,
    DirectWeightReasoner,
    LLMOutputParseError,
    MemoryStore,
    MockBackend,
    format_digest,
    make_record,
    parse_llm_json,
)
from cascade_qos.tiers.validation import default_degenerate_threshold, validate_agent_output
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS, CandidatePool, System1Proposal


class _FakeEmbedder:
    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.warmed = False

    def warmup(self) -> None:
        self.warmed = True

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for ch in text.encode("utf-8"):
            vec[ch % self.dim] += 1.0
        return vec


class _FakeSystem1:
    def __init__(self, confidence: float = 0.9, weights=None, strategy: str = "topsis"):
        self.confidence = confidence
        self.weights = weights
        self.strategy = strategy
        self.calls = 0
        self.warmed = False

    def warmup(self) -> None:
        self.warmed = True

    def predict_intent(self, task_description, attribute_cols, tool_menu) -> System1Proposal:
        self.calls += 1
        w = self.weights or {c: 1.0 / len(attribute_cols) for c in attribute_cols}
        return System1Proposal(
            weights=w,
            strategy=self.strategy,
            confidence=self.confidence,
            per_query_confidences={c: self.confidence for c in attribute_cols},
        )


def test_semantic_index_threshold_and_shape_safety(tmp_path):
    idx = SemanticIndex(tmp_path / "idx.db", _FakeEmbedder(dim=16))
    w = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}
    assert idx.query("streaming video", similarity_threshold=0.85) is None
    idx.add("streaming video", w, "topsis")

    hit = idx.query("streaming video", similarity_threshold=0.99)
    assert hit is not None and hit.similarity == pytest.approx(1.0, abs=1e-5)

    miss = idx.query("completely different banking compliance audit", similarity_threshold=0.99)
    assert miss is None

    # Mismatched embedder dimension in same DB is safely skipped
    idx_other = SemanticIndex(tmp_path / "idx.db", _FakeEmbedder(dim=32))
    assert idx_other.query("streaming video", similarity_threshold=0.5) is None


def test_validation_gate_all_failure_modes():
    assert default_degenerate_threshold(2) == 0.95
    assert default_degenerate_threshold(4) == 0.90
    assert default_degenerate_threshold(9) == 0.85

    # None / bad strategy / missing weights / unknown attr / non-numeric / negative / zero-sum
    for bad in [
        None,
        {"weights": {"throughput": 1.0}, "strategy": "bad_strat"},
        {"strategy": "topsis"},
        {"weights": {"unknown_attr": 1.0}, "strategy": "topsis"},
        {"weights": {"throughput": "nan_str"}, "strategy": "topsis"},
        {"weights": {"throughput": -0.1, "availability": 1.1}, "strategy": "topsis"},
        {"weights": {"throughput": 0.0, "availability": 0.0}, "strategy": "topsis"},
    ]:
        res = validate_agent_output(bad, "streaming", QWS_ATTRIBUTE_COLUMNS)
        assert res.fallback_triggered
        assert abs(sum(res.weights.values()) - 1.0) < 1e-6
        assert set(res.weights.keys()) == set(QWS_ATTRIBUTE_COLUMNS)

    # Just under threshold (0.84 <= 0.85) passes; over (0.90 > 0.85) fails
    under_w = {c: (0.84 if c == "throughput" else 0.16 / 8) for c in QWS_ATTRIBUTE_COLUMNS}
    assert not validate_agent_output({"weights": under_w, "strategy": "topsis"}, "streaming", QWS_ATTRIBUTE_COLUMNS).fallback_triggered

    over_w = {c: (0.90 if c == "throughput" else 0.10 / 8) for c in QWS_ATTRIBUTE_COLUMNS}
    assert validate_agent_output({"weights": over_w, "strategy": "topsis"}, "streaming", QWS_ATTRIBUTE_COLUMNS).fallback_triggered

    # 2-attribute schema allows 90/10 but rejects 96/4
    assert not validate_agent_output(
        {"weights": {"response_time": 0.10, "throughput": 0.90}, "strategy": "topsis"},
        "streaming",
        ["response_time", "throughput"],
    ).fallback_triggered
    assert validate_agent_output(
        {"weights": {"response_time": 0.04, "throughput": 0.96}, "strategy": "topsis"},
        "streaming",
        ["response_time", "throughput"],
    ).fallback_triggered

    # Explicit degenerate_threshold override
    assert validate_agent_output(
        {"weights": {"response_time": 0.40, "throughput": 0.60}, "strategy": "topsis"},
        "streaming",
        ["response_time", "throughput"],
        degenerate_threshold=0.50,
    ).fallback_triggered


def test_laya_model_confidence_and_predict():
    with pytest.raises(ValueError):
        LayaDecisionModel(confidence_agg="max")  # type: ignore[arg-type]

    assert LayaDecisionModel._extract_confidence({"answer_confidence": 0.82}) == pytest.approx(0.82)
    assert LayaDecisionModel._extract_confidence({"probabilities": {"a": 0.2, "b": 0.75}}) == pytest.approx(0.75)
    assert LayaDecisionModel._extract_confidence({"probabilities": [0.1, 0.65]}) == pytest.approx(0.65)
    assert LayaDecisionModel._extract_confidence({"confidence": 0.55}) == pytest.approx(0.55)
    assert LayaDecisionModel._extract_confidence({}) == pytest.approx(1.0)

    class _MockLayaAgent:
        def predict(self, inputs, questions):
            answers = {k: {"score": 0.0, "answer_confidence": 0.5} for k in questions}
            answers["strategy"] = {"choice": "weighted_sum", "answer_confidence": 0.9}
            return {"answers": answers}

    m = LayaDecisionModel(confidence_agg="min")
    m._agent = _MockLayaAgent()
    prop = m.predict_intent("test", ["response_time", "throughput"], ["weighted_sum", "topsis"])
    assert prop.confidence == pytest.approx(0.5)
    assert prop.strategy == "weighted_sum"
    assert prop.weights == {"response_time": 0.5, "throughput": 0.5}


def test_parse_llm_json_and_memory_store(tmp_path):
    assert parse_llm_json('{"strategy": "topsis"}')["strategy"] == "topsis"
    assert parse_llm_json('Here:\n```json\n{"strategy": "topsis"}\n```')["strategy"] == "topsis"
    assert parse_llm_json('Sure: {"strategy": "topsis"} thanks')["strategy"] == "topsis"
    with pytest.raises(LLMOutputParseError):
        parse_llm_json("not json at all")
    with pytest.raises(LLMOutputParseError):
        parse_llm_json("[1, 2, 3]")

    assert format_digest([]) == ""
    mem = MemoryStore(tmp_path / "mem.jsonl")
    assert mem.nearest(np.ones(4), k=1) == []
    rec = make_record("streaming", np.ones(4), {"a": 1.0}, "topsis", "ok", False, None)
    mem.append(rec)
    mem.append(make_record("bad_shape", np.ones(2), {"a": 1.0}, "topsis", "ok", False, None))
    assert len(mem.nearest(np.ones(4), k=2, query_task="streaming")) == 1
    assert mem.record_outcome(rec.record_id, {"regret": 0.0}) is True
    assert mem.record_outcome("missing_id", {"regret": 0.0}) is False
    assert "streaming" in format_digest(mem.load_all())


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
    from cascade_qos.tiers.tier2_llm import OllamaBackend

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


def test_gemini_decision_model_payload_normalization_and_retry(monkeypatch):
    from types import SimpleNamespace
    from cascade_qos.tiers.rate_limit import RateLimiter
    from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel

    captured = {}

    class _RateLimitErr(Exception):
        status_code = 429

    class _FakeDecisions:
        def __init__(self):
            self.calls = 0

        def create(self, *, model, input, questions):
            self.calls += 1
            if self.calls == 1:
                raise _RateLimitErr("429 Too Many Requests")
            captured["model"] = model
            captured["input"] = input
            captured["questions"] = questions
            answers = {}
            for i, col in enumerate(QWS_ATTRIBUTE_COLUMNS):
                answers[f"weight_{col}"] = SimpleNamespace(score=float(i + 1), confidence=0.8 if i == 0 else 0.9)
            answers["strategy"] = SimpleNamespace(choice="topsis", confidence=0.95)
            return SimpleNamespace(answers=answers)

    fake_client = SimpleNamespace(decisions=_FakeDecisions())
    monkeypatch.setattr("cascade_qos.tiers.rate_limit.time.sleep", lambda s: None)

    m_mean = GeminiDecisionModel(
        model_id="gemini-decision-1",
        mode="score",
        confidence_agg="mean",
        api_key="test-key",
        rate_limiter=RateLimiter(0.0),
        backoff_base_s=0.01,
        backoff_max_s=0.05,
    )
    m_mean._client = fake_client
    prop = m_mean.predict_intent("low latency streaming", QWS_ATTRIBUTE_COLUMNS, ["weighted_sum", "topsis", "skyline_then_topsis"])

    assert captured["model"] == "gemini-decision-1"
    assert captured["input"] == "low latency streaming"
    qs = captured["questions"]
    assert len(qs) == 10
    score_qs = [k for k, v in qs.items() if v["type"] == "score"]
    choice_qs = [k for k, v in qs.items() if v["type"] == "choice"]
    assert len(score_qs) == 9 and len(choice_qs) == 1
    assert len(qs["weight_response_time"]["criteria"]) == 5
    assert abs(sum(prop.weights.values()) - 1.0) < 1e-9
    assert prop.strategy == "topsis"
    expected_mean = (0.8 + 0.9 * 8 + 0.95) / 10.0
    assert prop.confidence == pytest.approx(expected_mean)
    assert m_mean.last_retry_count == 1

    fake_client.decisions.calls = 1
    m_min = GeminiDecisionModel(model_id="gemini-decision-1", mode="score", confidence_agg="min", api_key="test-key")
    m_min._client = fake_client
    prop_min = m_min.predict_intent("low latency streaming", QWS_ATTRIBUTE_COLUMNS, ["weighted_sum", "topsis", "skyline_then_topsis"])
    assert prop_min.confidence == pytest.approx(0.8)


def test_gemini_decision_choice_mode_mixture_and_validation():
    from types import SimpleNamespace
    from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel

    captured = {}

    class _FakeChoiceDecisions:
        def create(self, *, model, input, questions):
            captured["questions"] = questions
            return SimpleNamespace(answers={
                "qos_archetype": SimpleNamespace(
                    choice="high_throughput_streaming",
                    confidence=0.80,
                    probabilities={"high_throughput_streaming": 0.80, "iot_reliable_edge": 0.20},
                ),
                "mcdm_strategy": SimpleNamespace(choice="topsis", confidence=0.90),
            })

    m = GeminiDecisionModel(model_id="gemini-decision-1", mode="choice", confidence_agg="mean", api_key="test-key")
    m._client = SimpleNamespace(decisions=_FakeChoiceDecisions())
    prop = m.predict_intent("live sports feed", QWS_ATTRIBUTE_COLUMNS, ["weighted_sum", "topsis", "skyline_then_topsis"])

    assert set(captured["questions"].keys()) == {"qos_archetype", "mcdm_strategy"}
    assert all(v["type"] == "choice" for v in captured["questions"].values())
    assert abs(sum(prop.weights.values()) - 1.0) < 1e-9
    assert prop.strategy == "topsis"
    assert prop.confidence == pytest.approx(0.85)
    assert not validate_agent_output({"weights": prop.weights, "strategy": prop.strategy, "justification": "choice"}, "live sports feed", QWS_ATTRIBUTE_COLUMNS).fallback_triggered


def test_build_backend_from_config_providers_and_toml(monkeypatch, tmp_path):
    from cascade_qos.config import LLMConfig, load_config, load_dotenv
    from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel, build_system1_from_config
    from cascade_qos.tiers.tier2_llm import OllamaBackend, OpenAIBackend, build_backend_from_config

    monkeypatch.setenv("NVIDIA_API_KEY", "nv-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

    b_nim = build_backend_from_config(LLMConfig(provider="nvidia_nim", model="meta/llama-3.3-70b-instruct", base_url="https://integrate.api.nvidia.com/v1", api_key_env="NVIDIA_API_KEY"))
    assert isinstance(b_nim, OpenAIBackend)
    assert b_nim.base_url == "https://integrate.api.nvidia.com/v1"
    assert b_nim.api_key_env == "NVIDIA_API_KEY"

    b_gem = build_backend_from_config(LLMConfig(provider="gemini", model="gemini-4-hydrogen", base_url=None, api_key_env="GEMINI_API_KEY"))
    assert isinstance(b_gem, OpenAIBackend)
    assert b_gem.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert b_gem.api_key_env == "GEMINI_API_KEY"

    b_groq = build_backend_from_config(LLMConfig(provider="groq", model="llama-3.3-70b-versatile", base_url=None, api_key_env="GROQ_API_KEY"))
    assert isinstance(b_groq, OpenAIBackend)
    assert b_groq.base_url == "https://api.groq.com/openai/v1"
    assert b_groq.api_key_env == "GROQ_API_KEY"

    b_ollama = build_backend_from_config(LLMConfig(provider="ollama", model="qwen2.5:1.5b", base_url=None, api_key_env=""))
    assert isinstance(b_ollama, OllamaBackend)
    assert b_ollama.host == "http://127.0.0.1:11434"

    env_file = tmp_path / ".env"
    env_file.write_text('TEST_LOAD_KEY="abc123"\n# comment\n', encoding="utf-8")
    monkeypatch.delenv("TEST_LOAD_KEY", raising=False)
    load_dotenv(env_file)
    import os
    assert os.environ["TEST_LOAD_KEY"] == "abc123"

    cfg = load_config("config.yaml")
    assert cfg.cascade.tier1_backend in {"gemini_decision", "laya"}
    assert cfg.llm.provider in {"nvidia_nim", "groq", "gemini", "openai", "anthropic", "ollama"}
    assert cfg.rate_limit.tier1_min_interval_s > 0
    assert cfg.rate_limit.tier2_min_interval_s > 0
    assert isinstance(build_system1_from_config(cfg), GeminiDecisionModel)
    assert isinstance(build_system1_from_config(cfg, tier1_backend="laya"), LayaDecisionModel)


def test_local_embedding_tier1():
    from cascade_qos.config import load_config
    from cascade_qos.tiers.tier1_gemini_decision import build_system1_from_config
    from cascade_qos.tiers.tier1_local_embed import LocalEmbeddingTier1
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

    class _MockEmbedder:
        def warmup(self) -> None:
            pass

        def embed(self, text: str) -> np.ndarray:
            t = text.lower()
            if "gpu" in t or "pytorch" in t or "cuda" in t or "deep learning" in t:
                return np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if "ram" in t or "memory" in t or "redis" in t:
                return np.array([0.0, 1.0, 0.0], dtype=np.float32)
            return np.array([0.4, 0.4, 0.8], dtype=np.float32)

    m_near = LocalEmbeddingTier1(embedder=_MockEmbedder(), mode="nearest")
    p_near = m_near.predict_intent("PyTorch GPU training", CLOUD_IAAS_ATTRIBUTE_COLUMNS, ("weighted_sum", "topsis"))
    assert m_near.last_archetype == "gpu_accelerated"
    assert sum(p_near.weights.values()) == pytest.approx(1.0)
    assert p_near.per_query_confidences["max_sim"] == pytest.approx(1.0)
    assert p_near.per_query_confidences["margin"] > 0.0

    m_soft = LocalEmbeddingTier1(embedder=_MockEmbedder(), mode="softmax_mix", temperature=0.1)
    p_soft = m_soft.predict_intent("balanced hybrid", CLOUD_IAAS_ATTRIBUTE_COLUMNS, ("weighted_sum", "topsis"))
    assert sum(p_soft.weights.values()) == pytest.approx(1.0)
    assert set(p_soft.weights.keys()) == set(CLOUD_IAAS_ATTRIBUTE_COLUMNS)

    cfg = load_config("config.yaml")
    assert isinstance(build_system1_from_config(cfg, tier1_backend="local_embed"), LocalEmbeddingTier1)
    assert isinstance(build_system1_from_config(cfg, tier1_backend="local_embed_softmax"), LocalEmbeddingTier1)


def test_direct_weight_reasoner_cloud_iaas_anchors_and_strict_json(tmp_path):
    import pandas as pd
    from cascade_qos.data.tasks import CLOUD_IAAS_TASK_PROFILE_BY_KEY, CLOUD_IAAS_TASKS
    from cascade_qos.tiers.tier2_llm import PoolPerception
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

    class _SpyBackend:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.last_system_prompt = ""

        def complete(self, system_prompt: str, user_prompt: str, json_schema=None):
            self.last_system_prompt = system_prompt
            return self.reply, {"prompt_tokens": 10, "completion_tokens": 10}

    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    unnorm = {c: (4.0 if c in ("vcpu", "memory_gb") else 1.0) for c in attrs}
    spy = _SpyBackend(json.dumps({"weights": unnorm, "strategy": "weighted_sum", "justification": "ok"}))
    perc = PoolPerception(
        n_candidates=10,
        attribute_cols=list(attrs),
        variance={c: 0.1 for c in attrs},
        pairwise_correlation={},
        conflict_score=0.0,
        outlier_fraction=0.0,
        missing_fraction=0.0,
    )
    reasoner = DirectWeightReasoner()
    parsed, _, _ = reasoner.decide(spy, "CPU heavy API with low spot price", perc, attrs)
    for k in CLOUD_IAAS_TASK_PROFILE_BY_KEY:
        assert k in spy.last_system_prompt
    for t in CLOUD_IAAS_TASKS:
        if t.tier in ("medium", "hard"):
            assert t.description not in spy.last_system_prompt
    assert sum(parsed["weights"].values()) == pytest.approx(1.0)
    assert set(parsed["weights"].keys()) == set(attrs)

    bad_backend = MockBackend(fixed_response=json.dumps({"weights": {"vcpu": "bad"}, "strategy": "weighted_sum"}))
    agent = AgentController(bad_backend, attrs, tmp_path / "bad_mem.jsonl", reasoning_strategy=DirectWeightReasoner())
    pool = CandidatePool(pd.DataFrame([{c: 0.5 for c in attrs}], index=["s0"]), attrs)
    dec = agent.decide("compute task", pool, use_memory=False, use_cache=False)
    assert dec.fallback_triggered


def test_cascade_separate_escalation_and_write_back_gates(tmp_path):
    import pandas as pd
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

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


def test_exact_hash_index_normalization():
    from cascade_qos.tiers.tier0_index import ExactHashIndex

    idx = ExactHashIndex()
    w = {"vcpu": 0.5, "memory_gb": 0.5}
    idx.add("  Compute   Heavy\nWorkload ", w, "weighted_sum")
    hit = idx.query("compute heavy workload", expected_attributes=["vcpu", "memory_gb"])
    assert hit is not None
    assert hit.similarity == 1.0
    assert hit.weights == w
    assert idx.query("compute heavy workloads", expected_attributes=["vcpu", "memory_gb"]) is None
    assert idx.query("compute heavy workload", expected_attributes=["vcpu"]) is None


def test_paraphrase_seeding_respects_allow_t2_wb(tmp_path):
    import pandas as pd
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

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
    import pandas as pd
    from cascade_qos.tiers.cascade import compute_pool_perception
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    # 10 tight cluster rows + 3 extreme outlier rows -> outlier_fraction >= 0.15
    rows = [{c: 0.5 + 0.01 * (i % 3) for c in attrs} for i in range(10)]
    for j in range(3):
        rows.append({c: (0.99 if k % 2 == 0 else 0.01) for k, c in enumerate(attrs)})
    outlier_pool = CandidatePool(pd.DataFrame(rows, index=[f"s{i}" for i in range(len(rows))]), attrs)

    perc = compute_pool_perception(outlier_pool)
    assert perc.outlier_fraction >= 0.15
    assert 0.0 <= perc.conflict_score <= 1.0

    w = {c: 1.0 / len(attrs) for c in attrs}
    agent = AgentController(
        MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "weighted_sum", "justification": "llm"})),
        attrs,
        tmp_path / "mem_route.jsonl",
        reasoning_strategy=DirectWeightReasoner(),
    )
    idx = SemanticIndex(tmp_path / "route_idx.db", _FakeEmbedder())
    cas = CascadeController(
        agent,
        idx,
        _FakeSystem1(confidence=0.95, weights=w, strategy="weighted_sum"),
        similarity_threshold=0.85,
        confidence_threshold=0.70,
        allow_tier2_write_back=False,
    )
    dec = cas.decide_with_caches("general compute workload", outlier_pool, strategy_override=None)
    assert dec.perception.outlier_fraction >= 0.15
    assert dec.strategy in {"topsis", "skyline_then_topsis"}

    dec_override = cas.decide_with_caches("general compute workload", outlier_pool, strategy_override="weighted_sum")
    assert dec_override.strategy == "weighted_sum"


def test_supervised_regressor_outputs_simplex_weights():
    from cascade_qos.tiers.tier1_supervised import SupervisedWeightRegressor
    from cascade_qos.tiers.validation import DEFAULT_TOOL_MENU
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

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
    import pandas as pd
    from cascade_qos.tiers.tier1_supervised import NonDecoupledLLMCascade
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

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


