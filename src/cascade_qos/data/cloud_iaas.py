from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from cascade_qos.data.preprocessing import normalize_benefit_oriented, sample_candidate_pool
from cascade_qos.types import (
    CLOUD_IAAS_ATTRIBUTE_COLUMNS,
    CLOUD_IAAS_COST_ATTRIBUTES,
    SERVICE_ID_COL,
    CandidatePool,
)

VANTAGE_URLS: Dict[str, str] = {
    "aws": "https://instances.vantage.sh/instances.json",
    "azure": "https://instances.vantage.sh/azure/instances.json",
    "gcp": "https://instances.vantage.sh/gcp/instances.json",
}
AZURE_RETAIL_FALLBACK_URL = (
    "https://prices.azure.com/api/retail/prices?$filter=serviceName eq 'Virtual Machines'"
)

_GBPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:gbps|gb/s|gigabit)", re.IGNORECASE)
_MBPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:mbps|mb/s|megabit)", re.IGNORECASE)


def _parse_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if pd.notna(f) else None
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in {"n/a", "na", "none", "null", "unknown", "variable"}:
        return None
    try:
        f = float(s)
        return f if pd.notna(f) else None
    except ValueError:
        m = re.search(r"(\d+(?:\.\d+)?)", s)
        return float(m.group(1)) if m else None


def _parse_network_gbps(item: Dict[str, Any]) -> float:
    raw = item.get("network_performance")
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    if isinstance(raw, str):
        m_gb = _GBPS_RE.search(raw)
        if m_gb:
            return float(m_gb.group(1))
        m_mb = _MBPS_RE.search(raw)
        if m_mb:
            return float(m_mb.group(1)) / 1000.0
        low = raw.strip().lower()
        mapping = {
            "very low": 0.1,
            "low": 0.25,
            "low to moderate": 0.5,
            "moderate": 1.0,
            "high": 5.0,
            "very high": 10.0,
        }
        if low in mapping:
            return mapping[low]
    bw = _parse_float(item.get("max_network_bandwidth"))
    if bw is not None and bw > 0:
        return bw / 1000.0 if bw > 200 else bw
    return 1.0


def _parse_storage_gb(item: Dict[str, Any]) -> float:
    storage = item.get("storage")
    if isinstance(storage, dict):
        size = _parse_float(storage.get("size"))
        devices = _parse_float(storage.get("devices")) or 1.0
        if size is not None and size > 0:
            return size * devices
        total = _parse_float(storage.get("total_size") or storage.get("size_gb"))
        if total is not None and total > 0:
            return total
    elif isinstance(storage, (int, float, str)):
        val = _parse_float(storage)
        if val is not None and val > 0:
            return val
    local_ssd = item.get("local_ssd")
    if isinstance(local_ssd, (int, float)):
        return max(0.0, float(local_ssd))
    if isinstance(local_ssd, bool) and local_ssd:
        return 375.0
    return 0.0


def _download_file(url: str, dest: Path, timeout: int = 120, max_retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            if len(resp.content) < 100:
                raise ValueError(f"Downloaded file from {url} is too small ({len(resp.content)} bytes)")
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(dest)
            return
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(2.0 ** attempt)
    raise RuntimeError(f"Failed to download {url}: {last_err}") from last_err


def _fetch_azure_retail_fallback(dest: Path, timeout: int = 120, max_pages: int = 30) -> None:
    items: List[Dict[str, Any]] = []
    next_url: Optional[str] = AZURE_RETAIL_FALLBACK_URL
    pages = 0
    while next_url and pages < max_pages:
        resp = requests.get(next_url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        items.extend(payload.get("Items", []))
        next_url = payload.get("NextPageLink")
        pages += 1
    if not items:
        raise RuntimeError("Azure retail prices fallback returned 0 items")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(items), encoding="utf-8")


def download_cloud_iaas(
    dest_dir: Path | str = "data/raw/cloud_iaas",
    force: bool = False,
    timeout: int = 120,
    max_retries: int = 3,
) -> Dict[str, Path]:
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for provider, url in VANTAGE_URLS.items():
        dest = out_dir / f"{provider}.json"
        if force or not dest.exists() or dest.stat().st_size < 100:
            try:
                _download_file(url, dest, timeout=timeout, max_retries=max_retries)
            except Exception as exc:
                if provider == "azure":
                    _fetch_azure_retail_fallback(dest, timeout=timeout)
                else:
                    raise RuntimeError(f"Download failed for {provider} ({url}): {exc}") from exc
        paths[provider] = dest
    return paths


def _expand_vantage_items(provider: str, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in items:
        inst = str(item.get("instance_type") or item.get("armSkuName") or "").strip()
        if not inst:
            continue
        vcpu = _parse_float(item.get("vCPU") if "vCPU" in item else item.get("vcpu"))
        mem = _parse_float(item.get("memory"))
        if vcpu is None or vcpu <= 0 or mem is None or mem <= 0:
            continue
        gpu = _parse_float(item.get("GPU")) or 0.0
        net = _parse_network_gbps(item)
        stor = _parse_storage_gb(item)
        pricing = item.get("pricing")
        if not isinstance(pricing, dict):
            continue
        for region, reg_data in pricing.items():
            if not isinstance(reg_data, dict):
                continue
            linux_p = reg_data.get("linux")
            if not isinstance(linux_p, dict):
                continue
            od = _parse_float(linux_p.get("ondemand"))
            if od is None or od <= 0:
                continue
            spot_raw = linux_p.get("spot_avg") or linux_p.get("spot_min") or linux_p.get("spot")
            spot = _parse_float(spot_raw)
            has_spot = spot is not None and spot > 0
            eff_spot = spot if has_spot else od
            rows.append(
                {
                    SERVICE_ID_COL: f"{provider}:{inst}:{region}",
                    "provider": provider,
                    "instance_type": inst,
                    "region": str(region),
                    "vcpu": float(vcpu),
                    "memory_gb": float(mem),
                    "gpu_count": float(gpu),
                    "network_gbps": float(net),
                    "storage_gb": float(stor),
                    "on_demand_usd_hr": float(od),
                    "spot_usd_hr": float(eff_spot),
                    "has_spot": bool(has_spot),
                    "is_synthetic": False,
                }
            )
    return rows


def build_cloud_iaas_catalog(
    raw_dir: Path | str = "data/raw/cloud_iaas",
    out_path: Path | str = "data/processed/cloud_iaas.parquet",
) -> pd.DataFrame:
    raw_p = Path(raw_dir)
    all_rows: List[Dict[str, Any]] = []
    for provider in ("aws", "azure", "gcp"):
        fpath = raw_p / f"{provider}.json"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing raw Cloud IaaS file: {fpath}")
        data = json.loads(fpath.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {fpath}")
        all_rows.extend(_expand_vantage_items(provider, data))
    if not all_rows:
        raise ValueError(f"No valid Cloud IaaS rows parsed from {raw_p}")
    df = pd.DataFrame(all_rows).drop_duplicates(subset=[SERVICE_ID_COL]).set_index(SERVICE_ID_COL, drop=False)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(out_p, index=False)
    except ImportError:
        pass
    return df


def load_cloud_iaas(
    data_dir: Path | str = "data",
    processed_path: Optional[Path | str] = None,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    d = Path(data_dir)
    proc = Path(processed_path) if processed_path else d / "processed" / "cloud_iaas.parquet"
    if proc.exists() and not force_rebuild:
        try:
            df = pd.read_parquet(proc)
            if SERVICE_ID_COL in df.columns:
                df = df.set_index(SERVICE_ID_COL, drop=False)
            return df
        except ImportError:
            pass
    return build_cloud_iaas_catalog(raw_dir=d / "raw" / "cloud_iaas", out_path=proc)


def load_cloud_iaas_normalized(
    data_dir: Path | str = "data",
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, bool]:
    df = load_cloud_iaas(data_dir=data_dir, force_rebuild=force_rebuild)
    norm = normalize_benefit_oriented(
        df,
        attribute_cols=CLOUD_IAAS_ATTRIBUTE_COLUMNS,
        cost_attributes=CLOUD_IAAS_COST_ATTRIBUTES,
    )
    return norm, False


def sample_cloud_iaas_pool(
    norm_df: pd.DataFrame,
    n: int,
    seed: int,
    replace: bool = False,
) -> CandidatePool:
    sampled = sample_candidate_pool(norm_df, n=n, seed=seed, replace=replace)
    return CandidatePool(
        df=sampled,
        attribute_cols=CLOUD_IAAS_ATTRIBUTE_COLUMNS,
        is_synthetic_data=False,
    )
