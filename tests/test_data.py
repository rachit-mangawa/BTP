from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cascade_qos.config import load_config
from cascade_qos.data.preprocessing import (
    impute_missing,
    inject_missingness,
    normalize_benefit_oriented,
    sample_candidate_pool,
)
from cascade_qos.data.qws import (
    QWS_EXPECTED_ROW_COUNT,
    generate_synthetic_qws,
    load_qws,
    load_qws_normalized,
    parse_qws_text,
)
from cascade_qos.data.tasks import (
    GLOBAL_FIXED_WEIGHTS,
    HELD_OUT_TASKS,
    TASK_LOOKUP_TABLE,
    TASK_PROFILES,
    WSDREAM_ATTRIBUTE_COLUMNS,
    WSDREAM_GLOBAL_FIXED_WEIGHTS,
    WSDREAM_TASK_LOOKUP_TABLE,
    WSDREAM_TASK_PROFILE_BY_KEY,
    WSDREAM_TASK_PROFILES,
    get_lookup_weights,
    get_wsdream_lookup_weights,
    nearest_profile_key,
)
from cascade_qos.data.wsdream import (
    aggregate_wsdream2_file,
    load_wsdream_dataset1,
    wsdream1_to_candidate_pool,
)
from cascade_qos.tiers.validation import default_degenerate_threshold
from cascade_qos.types import COST_ATTRIBUTES, QWS_ATTRIBUTE_COLUMNS


def test_load_default_config():
    cfg = load_config("config.yaml")
    assert cfg.llm.provider in {"nvidia_nim", "groq", "gemini", "openai", "anthropic", "ollama"}
    assert cfg.cascade.tier1_backend in {"gemini_decision", "laya"}
    assert cfg.cascade.similarity_threshold == 0.85
    assert cfg.protocol.drift.static_reevaluation_period == 1


def test_parse_qws_embedded_comma_and_comments():
    row1 = "100,95,10,90,80,85,80,10,50,SvcA,http://example.com/viewrep/~raw,r=1.2/a.wsdl"
    row2 = "200,90,5,85,75,80,75,20,40,SvcB,http://example.com/b.wsdl"
    with pytest.warns(UserWarning):
        df = parse_qws_text(f"## comment\n\n{row1}\n# another\n{row2}\n")
    assert len(df) == 2
    assert df.iloc[0]["wsdl_address"] == "http://example.com/viewrep/~raw,r=1.2/a.wsdl"
    assert df.index.is_unique


def test_parse_qws_malformed_row_and_non_numeric_raises():
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="11 fields"):
        parse_qws_text("1,2,3,4,5\n")
    bad_num = "not_a_num,95,10,90,80,85,80,10,50,SvcA,http://example.com/a.wsdl"
    with pytest.warns(UserWarning), pytest.raises(ValueError):
        parse_qws_text(bad_num + "\n")


def test_real_qws_row_count(real_qws_path):
    if not real_qws_path.exists():
        pytest.skip("Real QWS file not present")
    df = load_qws(real_qws_path)
    assert len(df) == QWS_EXPECTED_ROW_COUNT
    assert list(df[QWS_ATTRIBUTE_COLUMNS].columns) == QWS_ATTRIBUTE_COLUMNS


def test_load_qws_normalized_synthetic_fallback(tmp_path):
    df, is_synth = load_qws_normalized(tmp_path, allow_synthetic=True)
    assert is_synth is True
    assert len(df) == 100
    with pytest.raises(FileNotFoundError):
        load_qws_normalized(tmp_path, allow_synthetic=False)


def test_normalization_cost_inversion_and_zero_variance(synthetic_qws_raw):
    norm = normalize_benefit_oriented(synthetic_qws_raw, QWS_ATTRIBUTE_COLUMNS)
    vals = norm[QWS_ATTRIBUTE_COLUMNS].to_numpy()
    assert np.all((vals >= 0.0) & (vals <= 1.0))

    for cost_col in COST_ATTRIBUTES:
        max_idx = synthetic_qws_raw[cost_col].idxmax()
        assert norm.loc[max_idx, cost_col] == pytest.approx(0.0)
    max_avail_idx = synthetic_qws_raw["availability"].idxmax()
    assert norm.loc[max_avail_idx, "availability"] == pytest.approx(1.0)

    const_df = pd.DataFrame({"a": [5.0, 5.0, np.nan], "b": [1.0, 2.0, 3.0]})
    with pytest.warns(UserWarning, match="zero-variance"):
        out = normalize_benefit_oriented(const_df, ["a", "b"], cost_attributes=[])
    assert out["a"].iloc[0] == pytest.approx(0.5)
    assert np.isnan(out["a"].iloc[2])

    with pytest.raises(KeyError):
        normalize_benefit_oriented(const_df, ["missing_col"], cost_attributes=[])


def test_imputation_missingness_and_sampling(synthetic_qws_normalized):
    masked = inject_missingness(synthetic_qws_normalized, QWS_ATTRIBUTE_COLUMNS, fraction=0.2, seed=7)
    assert masked[QWS_ATTRIBUTE_COLUMNS].isnull().any().any()

    for strat in ("column_mean", "column_median", "neutral"):
        imp = impute_missing(masked, QWS_ATTRIBUTE_COLUMNS, strategy=strat)
        assert not imp[QWS_ATTRIBUTE_COLUMNS].isnull().any().any()

    with pytest.raises(ValueError):
        impute_missing(masked, QWS_ATTRIBUTE_COLUMNS, strategy="bad")
    with pytest.raises(ValueError):
        inject_missingness(synthetic_qws_normalized, QWS_ATTRIBUTE_COLUMNS, fraction=1.0, seed=0)

    p1 = sample_candidate_pool(synthetic_qws_normalized, n=20, seed=42)
    p2 = sample_candidate_pool(synthetic_qws_normalized, n=20, seed=42)
    assert p1.index.equals(p2.index)
    with pytest.raises(ValueError):
        sample_candidate_pool(synthetic_qws_normalized, n=0, seed=0)
    with pytest.raises(ValueError):
        sample_candidate_pool(synthetic_qws_normalized, n=len(synthetic_qws_normalized) + 1, seed=0)
    p_rep = sample_candidate_pool(synthetic_qws_normalized, n=len(synthetic_qws_normalized) + 5, seed=0, replace=True)
    assert len(p_rep) == len(synthetic_qws_normalized) + 5


def test_synthetic_unique_ids():
    df = generate_synthetic_qws(50, seed=9)
    assert df["is_synthetic"].all()
    assert df["service_id"].is_unique


def test_lookup_tables_and_wsdream_profiles():
    assert len(TASK_PROFILES) == 6
    assert len(HELD_OUT_TASKS) == 8
    assert abs(sum(GLOBAL_FIXED_WEIGHTS.values()) - 1.0) < 1e-6
    for p in TASK_PROFILES:
        w = get_lookup_weights(p.key, fallback="raise")
        assert abs(sum(w.values()) - 1.0) < 1e-6
        assert "cost" not in w

    assert get_lookup_weights("  Financial-Transaction ") == TASK_LOOKUP_TABLE["financial_transaction"]
    with pytest.raises(KeyError):
        get_lookup_weights("completely_unknown_xyz", fallback="raise")
    assert get_lookup_weights("completely_unknown_xyz", fallback="global") == GLOBAL_FIXED_WEIGHTS
    assert nearest_profile_key("completely_unknown_xyz") is None

    assert len(WSDREAM_ATTRIBUTE_COLUMNS) == 2
    assert abs(sum(WSDREAM_GLOBAL_FIXED_WEIGHTS.values()) - 1.0) < 1e-6
    thr2 = default_degenerate_threshold(2)
    for key, w in WSDREAM_TASK_LOOKUP_TABLE.items():
        assert max(w.values()) <= thr2
    assert WSDREAM_TASK_LOOKUP_TABLE["streaming"]["throughput"] > WSDREAM_TASK_LOOKUP_TABLE["streaming"]["response_time"]
    assert WSDREAM_TASK_LOOKUP_TABLE["iot_telemetry_ingestion"]["response_time"] > WSDREAM_TASK_LOOKUP_TABLE["iot_telemetry_ingestion"]["throughput"]
    assert get_wsdream_lookup_weights("streaming", fallback="raise") == WSDREAM_TASK_LOOKUP_TABLE["streaming"]
    assert get_wsdream_lookup_weights("unknown_xyz", fallback="global") == WSDREAM_GLOBAL_FIXED_WEIGHTS
    for p in WSDREAM_TASK_PROFILES:
        assert WSDREAM_TASK_PROFILE_BY_KEY[p.key] is p
        assert set(p.dominant_attributes).issubset(WSDREAM_ATTRIBUTE_COLUMNS)


def test_wsdream_loaders(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_wsdream_dataset1(tmp_path)

    rt = pd.DataFrame({10: [1.0, 2.0], 20: [3.0, np.nan]}, index=[0, 1])
    tp = pd.DataFrame({10: [10.0, 20.0], 20: [30.0, 40.0]}, index=[0, 1])
    pool = wsdream1_to_candidate_pool({"rt": rt, "tp": tp}, min_observations=2)
    assert list(pool.index) == [10]
    assert pool.loc[10, "response_time"] == pytest.approx(1.5)
    assert pool.loc[10, "throughput"] == pytest.approx(15.0)

    p = tmp_path / "rtdata.txt"
    p.write_text("0 0 0 1.5\n1 0 0 2.5\n0 1 1 -1\n", encoding="utf-8")
    with pytest.warns(UserWarning):
        means, counts = aggregate_wsdream2_file(
            p, "response_time", expected_users=2, expected_services=2, expected_timeslices=2
        )
    assert means.loc[0, 0] == pytest.approx(2.0)
    assert counts.loc[0, 0] == 2
    assert np.isnan(means.loc[1, 1])

    bad = tmp_path / "bad_rtdata.txt"
    bad.write_text("99 0 0 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside the documented range"):
        aggregate_wsdream2_file(bad, "response_time", expected_users=2, expected_services=2, expected_timeslices=2)


def test_cloud_iaas_tasks_and_lookup_fallback(tmp_path):
    from cascade_qos.data.tasks import (
        CLOUD_IAAS_GLOBAL_FIXED_WEIGHTS,
        CLOUD_IAAS_TASKS,
        GLOBAL_FIXED_WEIGHTS,
        HELD_OUT_TASKS,
        TASK_LOOKUP_TABLE,
        get_cloud_iaas_lookup_weights,
        get_lookup_weights,
    )
    from cascade_qos.eval.metrics import attribute_failure_mode
    from cascade_qos.tiers.tier0_index import SemanticIndex
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

    assert len(CLOUD_IAAS_TASKS) == 24
    assert sum(1 for t in CLOUD_IAAS_TASKS if t.tier == "easy") == 8
    assert sum(1 for t in CLOUD_IAAS_TASKS if t.tier == "medium") == 8
    assert sum(1 for t in CLOUD_IAAS_TASKS if t.tier == "hard") == 8
    for t in CLOUD_IAAS_TASKS:
        assert set(t.weights.keys()) == set(CLOUD_IAAS_ATTRIBUTE_COLUMNS)
        assert sum(t.weights.values()) == pytest.approx(1.0)
    assert get_cloud_iaas_lookup_weights("unknown_xyz", fallback="global") == CLOUD_IAAS_GLOBAL_FIXED_WEIGHTS

    matched_non_global = sum(
        1 for h in HELD_OUT_TASKS if get_lookup_weights(h.description) != GLOBAL_FIXED_WEIGHTS
    )
    assert matched_non_global >= 4

    class _DummyEmbedder:
        def warmup(self) -> None:
            pass

        def embed(self, text: str) -> np.ndarray:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    idx = SemanticIndex(tmp_path / "idx.db", _DummyEmbedder())
    idx.add("streaming video", TASK_LOOKUP_TABLE["streaming"], "topsis")
    assert idx.query("streaming video", expected_attributes=QWS_ATTRIBUTE_COLUMNS) is not None
    assert idx.query("streaming video", expected_attributes=["response_time", "throughput"]) is None

    assert (
        attribute_failure_mode(
            "baseline", 0.2, GLOBAL_FIXED_WEIGHTS, TASK_LOOKUP_TABLE["streaming"], "topsis", "weighted_sum", QWS_ATTRIBUTE_COLUMNS
        )
        == "baseline_error"
    )


def test_family_disjoint_split_has_zero_overlap():
    from scipy.optimize import linprog

    from cascade_qos.data.tasks import CLOUD_IAAS_LOOKUP_TABLE, CLOUD_IAAS_SPLITS
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

    assert set(CLOUD_IAAS_SPLITS.keys()) == {"train", "cal", "test"}

    f_train = {t.family_id for t in CLOUD_IAAS_SPLITS["train"]}
    f_cal = {t.family_id for t in CLOUD_IAAS_SPLITS["cal"]}
    f_test = {t.family_id for t in CLOUD_IAAS_SPLITS["test"]}
    assert len(f_train) >= 25 and len(f_cal) >= 50 and len(f_test) >= 50
    assert f_train.isdisjoint(f_cal) and f_cal.isdisjoint(f_test) and f_train.isdisjoint(f_test)

    total_strings = sum(1 + len(t.paraphrases) for split in CLOUD_IAAS_SPLITS.values() for t in split)
    assert total_strings >= 250

    assert all(not t.is_ood for t in CLOUD_IAAS_SPLITS["train"])
    assert all(not t.is_ood for t in CLOUD_IAAS_SPLITS["cal"])
    assert any(t.is_ood for t in CLOUD_IAAS_SPLITS["test"])

    cols = list(CLOUD_IAAS_ATTRIBUTE_COLUMNS)
    a_hull = np.column_stack([[CLOUD_IAAS_LOOKUP_TABLE[k][c] for c in cols] for k in CLOUD_IAAS_LOOKUP_TABLE])
    a_eq = np.vstack([a_hull, np.ones((1, a_hull.shape[1]))])
    c_obj = np.zeros(a_hull.shape[1])

    for split_name, tasks in CLOUD_IAAS_SPLITS.items():
        for t in tasks:
            assert t.family_id, f"{t.task_key} in {split_name} missing family_id"
            assert len(t.paraphrases) >= 1, f"{t.task_key} in {split_name} needs >= 2 total strings"
            assert set(t.weights.keys()) == set(CLOUD_IAAS_ATTRIBUTE_COLUMNS)
            assert all(v >= 0.0 for v in t.weights.values())
            assert sum(t.weights.values()) == pytest.approx(1.0)
            if t.is_ood:
                b_eq = np.array([t.weights[c] for c in cols] + [1.0])
                lp_res = linprog(c_obj, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
                assert not lp_res.success, f"OOD task {t.task_key} lies inside CLOUD_IAAS_LOOKUP_TABLE convex hull"

