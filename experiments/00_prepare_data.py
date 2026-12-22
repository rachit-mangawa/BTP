#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from tabulate import tabulate

from cascade_qos.config import load_config
from cascade_qos.data.cloud_iaas import (
    VANTAGE_URLS,
    build_cloud_iaas_catalog,
    download_cloud_iaas,
    load_cloud_iaas,
)
from cascade_qos.data.preprocessing import normalize_benefit_oriented
from cascade_qos.data.qws import QWS_PRIMARY_URL, download_qws, load_qws
from cascade_qos.data.tasks import WSDREAM_ATTRIBUTE_COLUMNS
from cascade_qos.data.wsdream import WSDREAM2_ZENODO_RECORD_URL, download_wsdream_dataset2
from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, QWS_ATTRIBUTE_COLUMNS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _missing_pct(df: pd.DataFrame, cols: List[str]) -> float:
    if len(df) == 0 or not cols:
        return 0.0
    return float(df[cols].isna().mean().mean() * 100.0)


def _prepare_cloud_iaas(data_dir: Path, force: bool, verify_only: bool) -> Dict[str, Any]:
    raw_dir = data_dir / "raw" / "cloud_iaas"
    proc_path = data_dir / "processed" / "cloud_iaas.parquet"
    if verify_only:
        df = load_cloud_iaas(data_dir=data_dir, processed_path=proc_path, force_rebuild=False)
    else:
        download_cloud_iaas(dest_dir=raw_dir, force=force)
        df = build_cloud_iaas_catalog(raw_dir=raw_dir, out_path=proc_path)
    if bool(df.get("is_synthetic", pd.Series(dtype=bool)).any()):
        raise RuntimeError("cloud_iaas contains synthetic rows")
    if len(df) == 0:
        raise RuntimeError("cloud_iaas catalog is empty")
    return {
        "dataset": "cloud_iaas",
        "source_urls": list(VANTAGE_URLS.values()),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(df)),
        "attribute_cols": list(CLOUD_IAAS_ATTRIBUTE_COLUMNS),
        "missing_pct": round(_missing_pct(df, CLOUD_IAAS_ATTRIBUTE_COLUMNS), 4),
        "sha256": _sha256_file(proc_path),
        "is_synthetic_data": False,
    }


def _prepare_wsdream2(data_dir: Path, force: bool, verify_only: bool) -> Dict[str, Any]:
    raw_dir = data_dir / "raw" / "wsdream2"
    rt_path = raw_dir / "rtdata.txt"
    tp_path = raw_dir / "tpdata.txt"
    if not verify_only:
        download_wsdream_dataset2(dest_dir=raw_dir, force=force)
    if not (rt_path.exists() and tp_path.exists()):
        raise FileNotFoundError(f"Missing WS-DREAM #2 files in {raw_dir}")
    if rt_path.stat().st_size == 0 or tp_path.stat().st_size == 0:
        raise ValueError(f"Empty WS-DREAM #2 files in {raw_dir}")
    row_count = 0
    with rt_path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            row_count += chunk.count(b"\n")
    h = hashlib.sha256()
    for p in (rt_path, tp_path):
        with p.open("rb") as fh:
            while chunk := fh.read(4 * 1024 * 1024):
                h.update(chunk)
    return {
        "dataset": "wsdream2",
        "source_urls": [WSDREAM2_ZENODO_RECORD_URL],
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": int(row_count),
        "attribute_cols": list(WSDREAM_ATTRIBUTE_COLUMNS),
        "missing_pct": 0.0,
        "sha256": h.hexdigest(),
        "is_synthetic_data": False,
    }


def _prepare_qws(data_dir: Path, force: bool, verify_only: bool) -> Dict[str, Any]:
    raw_path = data_dir / "raw" / "qws" / "QWS_Dataset_v2.txt"
    proc_path = data_dir / "processed" / "qws_normalized.csv"
    if verify_only:
        if raw_path.exists():
            df = load_qws(raw_path)
            target_hash_path = raw_path
        elif proc_path.exists():
            df = pd.read_csv(proc_path)
            if bool(df.get("is_synthetic", pd.Series(dtype=bool)).any()):
                raise RuntimeError("qws_normalized.csv is synthetic")
            target_hash_path = proc_path
        else:
            raise FileNotFoundError(f"QWS dataset not found at {raw_path} or {proc_path}")
    else:
        if force or not raw_path.exists():
            download_qws(raw_path)
        df = load_qws(raw_path)
        df["is_synthetic"] = False
        norm = normalize_benefit_oriented(df, attribute_cols=QWS_ATTRIBUTE_COLUMNS)
        proc_path.parent.mkdir(parents=True, exist_ok=True)
        norm.to_csv(proc_path, index=False)
        target_hash_path = proc_path
    return {
        "dataset": "qws",
        "source_urls": [QWS_PRIMARY_URL],
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(df)),
        "attribute_cols": list(QWS_ATTRIBUTE_COLUMNS),
        "missing_pct": round(_missing_pct(df, QWS_ATTRIBUTE_COLUMNS), 4),
        "sha256": _sha256_file(target_hash_path),
        "is_synthetic_data": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and verify real datasets for cascade_qos.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", choices=["all", "cloud_iaas", "wsdream2", "qws"], default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg.paths.data_dir)
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / "manifest.json"

    targets = ["cloud_iaas", "wsdream2", "qws"] if args.dataset == "all" else [args.dataset]
    handlers = {
        "cloud_iaas": _prepare_cloud_iaas,
        "wsdream2": _prepare_wsdream2,
        "qws": _prepare_qws,
    }

    existing_manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}

    entries: Dict[str, Any] = dict(existing_manifest.get("datasets", {}))
    table_rows = []
    for name in targets:
        info = handlers[name](data_dir, args.force, args.verify_only)
        if info["is_synthetic_data"]:
            raise RuntimeError(f"Synthetic fallback forbidden for {name}")
        entries[name] = info
        table_rows.append(
            [
                info["dataset"],
                info["row_count"],
                len(info["attribute_cols"]),
                f"{info['missing_pct']:.2f}%",
                info["sha256"][:8],
                info["is_synthetic_data"],
            ]
        )

    manifest_path.write_text(json.dumps({"datasets": entries}, indent=2), encoding="utf-8")
    print(
        tabulate(
            table_rows,
            headers=["dataset", "rows", "attrs", "missing_%", "sha256[:8]", "is_synthetic"],
            tablefmt="github",
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
