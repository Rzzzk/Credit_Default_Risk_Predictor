"""Raw CSV ingestion and memory optimisation.

Ported from ``notebooks/01_data_preparing.ipynb`` so that the same code path is
used by the pipeline, the tests and any exploratory notebook.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_INT_TYPES = (np.int8, np.int16, np.int32, np.int64)
_FLOAT_TYPES = (np.float32, np.float64)


def reduce_mem_usage(df: pd.DataFrame, category_threshold: float = 0.5) -> pd.DataFrame:
    """Downcast numeric columns and convert low-cardinality text to ``category``.

    The Home Credit tables total ~2.5 GB as CSV; downcasting keeps the merged
    feature frame inside a few GB of RAM. Downcasting is lossy for floats
    (float64 -> float32) which is acceptable for tree models.

    Args:
        df: Frame to optimise (modified in place and returned).
        category_threshold: Convert an object column to ``category`` when its
            ratio of unique values to rows is below this.
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024**2

    for col in df.columns:
        col_type = df[col].dtype

        if pd.api.types.is_integer_dtype(col_type):
            c_min, c_max = df[col].min(), df[col].max()
            for dtype in _INT_TYPES:
                info = np.iinfo(dtype)
                if c_min >= info.min and c_max <= info.max:
                    df[col] = df[col].astype(dtype)
                    break

        elif pd.api.types.is_float_dtype(col_type):
            c_min, c_max = df[col].min(), df[col].max()
            finfo = np.finfo(np.float32)
            if pd.isna(c_min) or (c_min >= finfo.min and c_max <= finfo.max):
                df[col] = df[col].astype(np.float32)

        elif pd.api.types.is_object_dtype(col_type):
            if df[col].nunique(dropna=False) / max(len(df), 1) < category_threshold:
                df[col] = df[col].astype("category")

    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    logger.info(
        "reduce_mem_usage: %.1f MB -> %.1f MB (%.0f%% reduction)",
        start_mem,
        end_mem,
        100 * (start_mem - end_mem) / start_mem if start_mem else 0.0,
    )
    return df


def load_raw_table(
    raw_dir: str | Path,
    table: str,
    *,
    optimise: bool = True,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load one raw CSV table, optionally downcasting it.

    Args:
        raw_dir: Directory holding the Kaggle CSVs.
        table: Table name without the ``.csv`` suffix.
        optimise: Apply :func:`reduce_mem_usage`.
        nrows: Read only the first N rows (used by the sampled smoke pipeline).
    """
    path = Path(raw_dir) / f"{table}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Raw table {table!r} not found at {path}. Run `dvc pull` to fetch the data."
        )
    logger.info("Loading %s", path)
    df = pd.read_csv(path, nrows=nrows)
    return reduce_mem_usage(df) if optimise else df


def load_raw_tables(
    raw_dir: str | Path,
    tables: list[str],
    *,
    optimise: bool = True,
    nrows: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Load several raw tables into a name -> frame mapping."""
    return {t: load_raw_table(raw_dir, t, optimise=optimise, nrows=nrows) for t in tables}
