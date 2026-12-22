"""Resumable CSV experiment storage."""
from __future__ import annotations

import abc
import csv
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd


class ExperimentStorage(abc.ABC):
    @abc.abstractmethod
    def should_run(self, key_dict: Dict[str, Any]) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def record(self, row: Dict[str, Any]) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def load_all(self) -> pd.DataFrame:
        raise NotImplementedError


class CsvStorage(ExperimentStorage):
    """Thread-safe append-only CSV storage with O(1) dedup key lookup."""

    def __init__(self, csv_path: Path | str, key_columns: List[str], fieldnames: List[str]):
        self.csv_path = Path(csv_path)
        self.key_columns = list(key_columns)
        self.fieldnames = list(fieldnames)
        self._existing_keys: Optional[Set[Tuple]] = None
        self._lock = threading.Lock()

    def _load_existing_keys(self) -> Set[Tuple]:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return set()
        df = pd.read_csv(self.csv_path)
        if len(df) == 0:
            return set()
        try:
            return set(tuple(r) for r in df[self.key_columns].to_records(index=False))
        except KeyError:
            return set()

    def should_run(self, key_dict: Dict[str, Any]) -> bool:
        with self._lock:
            if self._existing_keys is None:
                self._existing_keys = self._load_existing_keys()
            key_tuple = tuple(key_dict[k] for k in self.key_columns)
            return key_tuple not in self._existing_keys

    def record(self, row: Dict[str, Any]) -> None:
        with self._lock:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
            if self._existing_keys is not None:
                self._existing_keys.add(tuple(row[k] for k in self.key_columns))

    def load_all(self) -> pd.DataFrame:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return pd.DataFrame(columns=self.fieldnames)
        return pd.read_csv(self.csv_path)
