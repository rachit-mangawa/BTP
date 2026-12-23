from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.mcdm.dispatch import ACTION_DISPATCH, score_pool
from scripts.mcdm.skyline import skyline, skyline_then_topsis
from scripts.mcdm.topsis import rank_topsis, topsis
from scripts.mcdm.weighted_sum import rank_weighted_sum, weighted_sum
from scripts.types import CandidatePool


def test_weighted_sum_exact_and_validation(small_2attr_pool):
    pool = CandidatePool(small_2attr_pool, ["attr1", "attr2"])
    scores = weighted_sum(pool, {"attr1": 0.6, "attr2": 0.4})
    assert scores["A"] == pytest.approx(0.56)
    assert scores["B"] == pytest.approx(0.60)
    assert scores["C"] == pytest.approx(0.56)
    assert scores["D"] == pytest.approx(0.30)

    # Renormalizes weights not summing to 1
    renorm = weighted_sum(pool, {"attr1": 6.0, "attr2": 4.0})
    assert renorm["B"] == pytest.approx(0.60)

    ranked = rank_weighted_sum(pool, {"attr1": 0.6, "attr2": 0.4})
    assert ranked.index[0] == "B"
    assert list(ranked["score"]) == sorted(ranked["score"], reverse=True)

    with pytest.raises(KeyError):
        weighted_sum(CandidatePool(small_2attr_pool, ["attr1", "missing"]), {"attr1": 0.5, "missing": 0.5})
    with pytest.raises(ValueError):
        weighted_sum(pool, {"attr1": 1.0})
    with pytest.raises(ValueError):
        weighted_sum(pool, {"attr1": -0.2, "attr2": 1.2})
    with pytest.raises(ValueError):
        weighted_sum(pool, {"attr1": 0.0, "attr2": 0.0})

    nan_pool = CandidatePool(small_2attr_pool.assign(attr1=[0.8, np.nan, 0.6, 0.3]), ["attr1", "attr2"])
    with pytest.raises(ValueError, match="NaN"):
        weighted_sum(nan_pool, {"attr1": 0.5, "attr2": 0.5})


def test_topsis_exact_and_edge_cases(small_2attr_pool):
    abc = CandidatePool(small_2attr_pool.loc[["A", "B", "C"]], ["attr1", "attr2"])
    scores = topsis(abc, {"attr1": 0.5, "attr2": 0.5})
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    # C=(0.6, 0.5) is balanced; distance to ideal (0.8,0.9) vs anti-ideal (0.4,0.2)
    assert scores["C"] == pytest.approx(np.hypot(0.1, 0.15) / (np.hypot(0.1, 0.2) + np.hypot(0.1, 0.15)))

    ranked = rank_topsis(abc, {"attr1": 0.5, "attr2": 0.5})
    assert list(ranked["score"]) == sorted(ranked["score"], reverse=True)

    single = CandidatePool(small_2attr_pool.iloc[:1], ["attr1", "attr2"])
    assert topsis(single, {"attr1": 0.5, "attr2": 0.5}).iloc[0] == pytest.approx(1.0)

    empty = CandidatePool(small_2attr_pool.iloc[:0], ["attr1", "attr2"])
    assert len(topsis(empty, {"attr1": 0.5, "attr2": 0.5})) == 0

    identical = CandidatePool(pd.DataFrame({"attr1": [0.5, 0.5], "attr2": [0.5, 0.5]}, index=["X", "Y"]), ["attr1", "attr2"])
    id_scores = topsis(identical, {"attr1": 0.5, "attr2": 0.5})
    assert not id_scores.isnull().any()
    assert np.allclose(id_scores.to_numpy(), 1.0)


def test_skyline_and_hybrid_edge_cases(small_2attr_pool):
    pool = CandidatePool(small_2attr_pool, ["attr1", "attr2"])
    sky = skyline(pool)
    assert set(sky) == {"A", "B", "C"}
    assert "D" not in set(sky)

    scores = skyline_then_topsis(pool, {"attr1": 0.5, "attr2": 0.5})
    assert scores["D"] == -1.0
    assert scores["A"] >= 0.0

    single = CandidatePool(small_2attr_pool.iloc[:1], ["attr1", "attr2"])
    assert list(skyline(single)) == ["A"]
    empty = CandidatePool(small_2attr_pool.iloc[:0], ["attr1", "attr2"])
    assert len(skyline(empty)) == 0


def test_action_dispatch_and_score_pool(small_2attr_pool):
    assert set(ACTION_DISPATCH.keys()) == {"weighted_sum", "topsis", "skyline_then_topsis"}
    pool = CandidatePool(small_2attr_pool, ["attr1", "attr2"])
    s = score_pool(pool, {"attr1": 0.5, "attr2": 0.5}, "topsis")
    assert s.index.equals(pool.index)
    with pytest.raises(ValueError, match="ACTION_DISPATCH"):
        score_pool(pool, {"attr1": 0.5, "attr2": 0.5}, "nonexistent")
