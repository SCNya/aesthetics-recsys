"""Streaming parquet writers so build does not hold every review text in RAM."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pa = None
    pq = None

TEXT_COLUMNS = ["review_id", "kp_id", "canonical_kp_id", "kion_item_id", "text_raw", "text", "text_masked"]
META_DROP_TEXT = ("text", "text_raw", "text_masked", "author", "author_name", "_author_name")


def slim_review(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in META_DROP_TEXT}


def schema_for(columns: list[str]):
    """Arrow schema for a review table. Unknown columns are strings."""
    if pa is None:
        return None
    types = {
        "review_id": pa.int64(),
        "kp_id": pa.int64(),
        "canonical_kp_id": pa.int64(),
        "kion_item_id": pa.int64(),
        "text_len": pa.int64(),
        "positive_rating": pa.int64(),
        "negative_rating": pa.int64(),
        "film_rating": pa.float64(),
        "film_rating_votes": pa.int64(),
        "rating_imdb": pa.float64(),
        "rating_film_critics": pa.float64(),
        "author_score": pa.float64(),
        "author_is_anonymous": pa.bool_(),
    }
    return pa.schema([pa.field(name, types.get(name, pa.string())) for name in columns])


class ParquetBatchWriter:
    """Write row batches to a parquet file without keeping them all in memory."""

    def __init__(
        self,
        path: Path,
        columns: Optional[list[str]] = None,
        compression: str = "snappy",
        schema=None,
    ):
        self.path = Path(path)
        self.columns = columns
        self.compression = compression
        self.schema = schema if schema is not None else (schema_for(columns) if columns else None)
        self._tmp = self.path.with_name(self.path.name + ".tmp")
        self._writer = None
        self._n = 0

    def write_rows(self, rows: Iterable[dict]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        frame = pd.DataFrame(rows)
        if self.columns:
            for col in self.columns:
                if col not in frame.columns:
                    frame[col] = None
            frame = frame[self.columns]
        if pa is None or pq is None:
            raise RuntimeError("pyarrow is required for streaming parquet writes")
        table = pa.Table.from_pandas(frame, schema=self.schema, preserve_index=False)
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self._tmp.exists():
                self._tmp.unlink()
            self._writer = pq.ParquetWriter(self._tmp, table.schema, compression=self.compression)
        else:
            table = table.cast(self._writer.schema)
        self._writer.write_table(table)
        self._n += len(rows)
        return len(rows)

    def close(self) -> int:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
            self._tmp.replace(self.path)
        elif not self.path.exists():
            # Empty output: still write an empty file with no rows if columns known.
            if self.columns and pa is not None:
                empty = pd.DataFrame({c: [] for c in self.columns})
                empty.to_parquet(self.path, index=False)
        return self._n

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            if self._tmp.exists():
                self._tmp.unlink()
            return False
        self.close()
        return False
