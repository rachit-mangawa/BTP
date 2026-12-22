"""QWS Dataset v2.0 loader and synthetic fallback generator."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS, SERVICE_ID_COL

QWS_NUMERIC_COLUMNS = list(QWS_ATTRIBUTE_COLUMNS)
QWS_ALL_RAW_COLUMNS = QWS_NUMERIC_COLUMNS + ["service_name", "wsdl_address"]
QWS_PRIMARY_URL = "https://raw.githubusercontent.com/mahsaa/Coopetition/master/QWS_Dataset_v2.txt"
QWS_EXPECTED_ROW_COUNT = 2507


def parse_qws_text(raw_text: str) -> pd.DataFrame:
    """Parse raw QWS_Dataset_v2.txt into a DataFrame, preserving embedded commas in WSDL."""
    lines = [
        line.rstrip("\n").rstrip("\r")
        for line in raw_text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) != QWS_EXPECTED_ROW_COUNT:
        warnings.warn(
            f"parse_qws_text: expected {QWS_EXPECTED_ROW_COUNT} data rows, found {len(lines)}.",
            stacklevel=2,
        )

    records = []
    bad_rows = 0
    for line in lines:
        parts = line.split(",", 10)
        if len(parts) != 11:
            bad_rows += 1
            continue
        records.append(parts)

    if bad_rows:
        raise ValueError(f"{bad_rows} row(s) did not parse into 11 fields with split(',', 10).")

    df = pd.DataFrame(records, columns=QWS_ALL_RAW_COLUMNS)
    for col in QWS_NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    df.insert(0, SERVICE_ID_COL, [f"qws_{i:04d}" for i in range(len(df))])
    return df.set_index(SERVICE_ID_COL, drop=False)


def load_qws(path: Path | str) -> pd.DataFrame:
    """Load and parse a local copy of QWS_Dataset_v2.txt."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"QWS dataset not found at {p}.")
    return parse_qws_text(p.read_text(encoding="utf-8", errors="replace"))


def download_qws(dest_path: Path | str, url: str = QWS_PRIMARY_URL, timeout: int = 30) -> Path:
    """Download raw QWS_Dataset_v2.txt to dest_path."""
    import requests

    p = Path(dest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    if len(resp.content) < 1000:
        raise ValueError(f"Downloaded QWS file from {url} is too small ({len(resp.content)} bytes).")
    p.write_bytes(resp.content)
    return p


_QWS_REFERENCE_STATS: Dict[str, Tuple[float, float, float, float]] = {
    "response_time": (37.0, 4989.67, 383.834, 564.362),
    "availability": (7.0, 100.0, 81.146, 18.701),
    "throughput": (0.10, 43.10, 9.036, 7.731),
    "successability": (8.0, 100.0, 83.887, 19.903),
    "reliability": (33.0, 89.0, 69.783, 8.575),
    "compliance": (33.0, 100.0, 88.434, 10.027),
    "best_practices": (50.0, 95.0, 79.308, 7.817),
    "latency": (0.25, 4140.35, 54.667, 191.709),
    "documentation": (1.0, 97.0, 31.320, 31.509),
}


def _sample_bounded(rng: np.random.Generator, n: int, lo: float, hi: float, mean: float, std: float) -> np.ndarray:
    rng_span = hi - lo
    m = (mean - lo) / rng_span
    v = (std / rng_span) ** 2
    max_feasible_v = m * (1 - m) * 0.999
    if 0 < m < 1 and 0 < v < max_feasible_v:
        common = m * (1 - m) / v - 1
        samples = rng.beta(m * common, (1 - m) * common, size=n)
        return lo + samples * rng_span
    return np.clip(rng.normal(loc=mean, scale=std, size=n), lo, hi)


def generate_synthetic_qws(n: int, seed: int = 0) -> pd.DataFrame:
    """Generate a synthetic QWS-schema DataFrame for smoke tests."""
    rng = np.random.default_rng(seed)
    data = {col: _sample_bounded(rng, n, *_QWS_REFERENCE_STATS[col]) for col in QWS_ATTRIBUTE_COLUMNS}
    df = pd.DataFrame(data)
    df.insert(0, SERVICE_ID_COL, [f"synthetic_{i:04d}" for i in range(n)])
    df["service_name"] = [f"SyntheticService{i}" for i in range(n)]
    df["wsdl_address"] = [f"http://synthetic.invalid/service{i}.wsdl" for i in range(n)]
    df["is_synthetic"] = True
    return df.set_index(SERVICE_ID_COL, drop=False)


def load_qws_normalized(data_dir: Path | str, allow_synthetic: bool = True) -> Tuple[pd.DataFrame, bool]:
    """Load normalized QWS DataFrame from processed CSV, raw QWS file, or synthetic fallback."""
    from cascade_qos.data.preprocessing import normalize_benefit_oriented

    base = Path(data_dir)
    norm_path = base / "processed" / "qws_normalized.csv"
    if norm_path.exists():
        df = pd.read_csv(norm_path, index_col=0)
        return df, bool(df.get("is_synthetic", pd.Series(dtype=bool)).any())
    raw_path = base / "raw" / "qws" / "QWS_Dataset_v2.txt"
    if raw_path.exists():
        return normalize_benefit_oriented(load_qws(raw_path), QWS_ATTRIBUTE_COLUMNS), False
    if allow_synthetic:
        return normalize_benefit_oriented(generate_synthetic_qws(100, seed=42), QWS_ATTRIBUTE_COLUMNS), True
    raise FileNotFoundError(f"QWS dataset not found under {base}")
