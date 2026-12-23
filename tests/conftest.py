from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.preprocessing import normalize_benefit_oriented  # noqa: E402
from scripts.types import QWS_ATTRIBUTE_COLUMNS  # noqa: E402


@pytest.fixture
def small_2attr_pool() -> pd.DataFrame:
    return pd.DataFrame(
        {"attr1": [0.8, 0.4, 0.6, 0.3], "attr2": [0.2, 0.9, 0.5, 0.3]},
        index=["A", "B", "C", "D"],
    )


@pytest.fixture
def synthetic_qws_raw() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    data = {col: rng.uniform(1.0, 100.0, size=200) for col in QWS_ATTRIBUTE_COLUMNS}
    data["service_name"] = [f"svc_{i}" for i in range(200)]
    data["wsdl_address"] = [f"http://example.com/svc_{i}.wsdl" for i in range(200)]
    return pd.DataFrame(data, index=pd.Index([f"svc_{i}" for i in range(200)], name="service_id"))


@pytest.fixture
def synthetic_qws_normalized(synthetic_qws_raw) -> pd.DataFrame:
    return normalize_benefit_oriented(synthetic_qws_raw, QWS_ATTRIBUTE_COLUMNS)
