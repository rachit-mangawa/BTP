"""Loaders for WS-DREAM Dataset #1 (static) and Dataset #2 (64 time slices)."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_SENTINEL = -1.0

WSDREAM1_FILES = ("userlist.txt", "wslist.txt", "rtMatrix.txt", "tpMatrix.txt")
WSDREAM1_BASE_URL = "https://raw.githubusercontent.com/LanternYing/Dataset/master/dataset%231"
WSDREAM1_EXPECTED_SHAPE = (339, 5825)

WSDREAM2_EXPECTED_USERS = 142
WSDREAM2_EXPECTED_SERVICES = 4500
WSDREAM2_EXPECTED_TIMESLICES = 64


def _read_matrix(path: Path) -> pd.DataFrame:
    mat = pd.read_csv(path, sep="\t", header=None)
    mat = mat.dropna(axis=1, how="all")
    return mat.replace(MISSING_SENTINEL, np.nan)


def download_wsdream_dataset1(dest_dir: Path | str, timeout: int = 60) -> Path:
    """Download all four WS-DREAM Dataset #1 files into dest_dir."""
    import requests

    p = Path(dest_dir)
    p.mkdir(parents=True, exist_ok=True)
    for fname in WSDREAM1_FILES:
        resp = requests.get(f"{WSDREAM1_BASE_URL}/{fname}", timeout=timeout)
        resp.raise_for_status()
        if len(resp.content) < 500:
            raise ValueError(f"Downloaded {fname} is too small ({len(resp.content)} bytes)")
        (p / fname).write_bytes(resp.content)
    return p


def load_wsdream_dataset1(data_dir: Path | str) -> dict[str, pd.DataFrame]:
    """Load WS-DREAM Dataset #1: per-(user, service) response time and throughput."""
    p = Path(data_dir)
    for fname in WSDREAM1_FILES:
        if not (p / fname).exists():
            raise FileNotFoundError(f"{fname} not found in {p}.")

    rt = _read_matrix(p / "rtMatrix.txt")
    tp = _read_matrix(p / "tpMatrix.txt")
    if rt.shape != WSDREAM1_EXPECTED_SHAPE or tp.shape != WSDREAM1_EXPECTED_SHAPE:
        warnings.warn(
            f"load_wsdream_dataset1: expected {WSDREAM1_EXPECTED_SHAPE}, got rt={rt.shape}, tp={tp.shape}.",
            stacklevel=2,
        )

    users = pd.read_csv(
        p / "userlist.txt",
        sep="\t",
        skiprows=2,
        header=None,
        names=["user_id", "ip_address", "country", "continent", "as_", "latitude", "longitude", "region", "city"],
        encoding="utf-8",
        encoding_errors="replace",
    ).set_index("user_id")
    services = pd.read_csv(
        p / "wslist.txt",
        sep="\t",
        skiprows=2,
        header=None,
        names=["service_id", "wsdl_address", "provider", "ip_address", "country", "continent", "as_", "latitude", "longitude", "region", "city"],
        encoding="utf-8",
        encoding_errors="replace",
    ).set_index("service_id")

    rt.index = users.index[: len(rt)]
    rt.columns = services.index[: rt.shape[1]]
    tp.index = users.index[: len(tp)]
    tp.columns = services.index[: tp.shape[1]]
    return {"rt": rt, "tp": tp, "users": users, "services": services}


def wsdream1_to_candidate_pool(
    wsdream1: dict[str, pd.DataFrame],
    min_observations: int = 30,
) -> pd.DataFrame:
    """Aggregate per-(user, service) measurements into one row per service."""
    rt, tp = wsdream1["rt"], wsdream1["tp"]
    n_obs = pd.concat([rt.notna().sum(axis=0), tp.notna().sum(axis=0)], axis=1).min(axis=1)
    out = pd.DataFrame(
        {
            "response_time": rt.mean(axis=0, skipna=True),
            "throughput": tp.mean(axis=0, skipna=True),
            "n_observations": n_obs,
        }
    )
    out = out[out["n_observations"] >= min_observations].copy()
    out.index.name = "service_id"
    return out


def aggregate_wsdream2_file(
    path: Path | str,
    value_name: str,
    *,
    expected_users: int = WSDREAM2_EXPECTED_USERS,
    expected_services: int = WSDREAM2_EXPECTED_SERVICES,
    expected_timeslices: int = WSDREAM2_EXPECTED_TIMESLICES,
    chunksize: int = 1_000_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate a Dataset #2 long file to service means per time slice."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    if min(expected_users, expected_services, expected_timeslices, chunksize) <= 0:
        raise ValueError("expected dimensions and chunksize must be positive")

    n_cells = expected_services * expected_timeslices
    sums = np.zeros(n_cells, dtype=np.float64)
    counts = np.zeros(n_cells, dtype=np.int64)
    seen_users = np.zeros(expected_users, dtype=bool)
    total_rows = 0

    reader = pd.read_csv(
        p,
        sep=r"\s+",
        header=None,
        names=["user_id", "service_id", "time_slice", value_name],
        dtype={
            "user_id": np.int32,
            "service_id": np.int32,
            "time_slice": np.int16,
            value_name: np.float64,
        },
        chunksize=chunksize,
        engine="c",
    )
    for chunk in reader:
        users = chunk["user_id"].to_numpy()
        services = chunk["service_id"].to_numpy()
        slices = chunk["time_slice"].to_numpy()
        values = chunk[value_name].to_numpy()
        if (
            np.any(users < 0)
            or np.any(users >= expected_users)
            or np.any(services < 0)
            or np.any(services >= expected_services)
            or np.any(slices < 0)
            or np.any(slices >= expected_timeslices)
        ):
            raise ValueError(f"{p} contains an ID outside the documented range")

        seen_users[users] = True
        valid = np.isfinite(values) & (values != MISSING_SENTINEL)
        flat_index = slices[valid].astype(np.int64) * expected_services + services[valid]
        sums += np.bincount(flat_index, weights=values[valid], minlength=n_cells)
        counts += np.bincount(flat_index, minlength=n_cells)
        total_rows += len(chunk)

    expected_rows = expected_users * expected_services * expected_timeslices
    if total_rows != expected_rows or int(seen_users.sum()) != expected_users:
        warnings.warn(
            f"{p.name}: expected {expected_rows} rows from {expected_users} users, "
            f"found {total_rows} rows from {int(seen_users.sum())} users",
            stacklevel=2,
        )

    means = np.full(n_cells, np.nan, dtype=np.float64)
    np.divide(sums, counts, out=means, where=counts > 0)
    columns = pd.RangeIndex(expected_services, name="service_id")
    index = pd.RangeIndex(expected_timeslices, name="time_slice")
    return (
        pd.DataFrame(means.reshape(expected_timeslices, expected_services), index=index, columns=columns),
        pd.DataFrame(counts.reshape(expected_timeslices, expected_services), index=index, columns=columns),
    )


def load_wsdream_dataset2_aggregated(
    data_dir: Path | str,
    *,
    chunksize: int = 1_000_000,
) -> dict[str, pd.DataFrame]:
    """Load and aggregate both real Dataset #2 QoS files."""
    p = Path(data_dir)
    rt, rt_counts = aggregate_wsdream2_file(p / "rtdata.txt", "response_time", chunksize=chunksize)
    tp, tp_counts = aggregate_wsdream2_file(p / "tpdata.txt", "throughput", chunksize=chunksize)
    return {"rt": rt, "tp": tp, "rt_counts": rt_counts, "tp_counts": tp_counts}


def load_wsdream_dataset2_long(path: Path | str, value_name: str = "value") -> pd.DataFrame:
    """Load a WS-DREAM Dataset #2 file in its four-column long format."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    df = pd.read_csv(
        p,
        sep=r"\s+",
        header=None,
        names=["user_id", "service_id", "time_slice", value_name],
        dtype={
            "user_id": np.int32,
            "service_id": np.int32,
            "time_slice": np.int16,
            value_name: np.float64,
        },
        engine="c",
    )
    df[value_name] = df[value_name].replace(MISSING_SENTINEL, np.nan)
    return df


WSDREAM2_ZENODO_RECORD_URL = "https://zenodo.org/api/records/1133476"


def download_wsdream_dataset2(
    dest_dir: Path | str = "data/raw/wsdream2",
    force: bool = False,
    timeout: int = 120,
) -> Path:
    import io
    import tarfile
    import zipfile
    import requests

    p = Path(dest_dir)
    p.mkdir(parents=True, exist_ok=True)
    rt_path = p / "rtdata.txt"
    tp_path = p / "tpdata.txt"
    if not force and rt_path.exists() and tp_path.exists():
        return p

    resp = requests.get(WSDREAM2_ZENODO_RECORD_URL, timeout=timeout)
    resp.raise_for_status()
    files = resp.json().get("files", [])
    if not files:
        raise RuntimeError(f"No files found in Zenodo record {WSDREAM2_ZENODO_RECORD_URL}")

    for fmeta in files:
        key = str(fmeta.get("key", ""))
        dl_url = fmeta.get("links", {}).get("self")
        if not dl_url:
            continue
        if key.lower() in {"rtdata.txt", "tpdata.txt"}:
            with requests.get(dl_url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with (p / key).open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
        elif key.lower().endswith(".zip"):
            r = requests.get(dl_url, timeout=timeout)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                for member in zf.namelist():
                    base = Path(member).name
                    if base in {"rtdata.txt", "tpdata.txt"}:
                        (p / base).write_bytes(zf.read(member))
        elif key.lower().endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar")):
            r = requests.get(dl_url, timeout=timeout)
            r.raise_for_status()
            with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:*") as tf:
                for member in tf.getmembers():
                    if member.isfile() and Path(member.name).name in {"rtdata.txt", "tpdata.txt"}:
                        extracted = tf.extractfile(member)
                        if extracted is not None:
                            (p / Path(member.name).name).write_bytes(extracted.read())

    if not (rt_path.exists() and tp_path.exists()):
        raise FileNotFoundError(f"Failed to obtain rtdata.txt and tpdata.txt into {p}")
    return p
