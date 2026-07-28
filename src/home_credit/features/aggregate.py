"""Aggregation of the historical tables onto one row per applicant.

Ported from ``notebooks/01_data_preparing.ipynb`` with three corrections that the
notebook version got wrong:

1. ``bureau_balance`` is actually merged into ``bureau`` before aggregation. The
   notebook carried a comment claiming this happened but never did it, so the
   monthly repayment-status history was silently dropped.
2. Secondary id columns (``SK_ID_PREV``, ``SK_ID_BUREAU``) are excluded from the
   aggregations. Taking the min/max/mean/sum of a surrogate key produces pure
   noise features.
3. Application-level domain ratios are added, including the well-known
   ``DAYS_EMPLOYED == 365243`` sentinel which otherwise poisons every statistic
   derived from that column.
"""

from __future__ import annotations

import gc
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ID_COLUMN = "SK_ID_CURR"
SECONDARY_IDS = ("SK_ID_PREV", "SK_ID_BUREAU")

#: ``DAYS_EMPLOYED`` uses this value as a "not employed" sentinel. Left as-is it
#: is ~1000 years and destroys the column's mean/std.
DAYS_EMPLOYED_SENTINEL = 365243


def default_prefix(table_name: str) -> str:
    """Reproduce the notebook's ``table[:4].upper() + '_'`` prefix convention."""
    return f"{table_name[:4].upper()}_"


def _flatten(columns, prefix: str) -> list[str]:
    return [f"{prefix}{top}_{stat.upper()}" for top, stat in columns]


def aggregate_table(
    df: pd.DataFrame,
    prefix: str,
    *,
    id_column: str = ID_COLUMN,
    numeric_aggs: tuple[str, ...] = ("min", "max", "mean", "sum"),
    categorical_aggs: tuple[str, ...] = ("mean", "sum"),
    drop_columns: tuple[str, ...] = SECONDARY_IDS,
) -> pd.DataFrame:
    """One-hot encode a historical table and aggregate it per applicant.

    Numeric columns get ``numeric_aggs``; the binary columns produced by
    one-hot encoding get ``categorical_aggs`` (``mean`` is the category's share
    of the applicant's history, ``sum`` its count).

    Returns:
        A frame indexed by ``id_column`` with ``prefix``-prefixed columns.
    """
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])

    numeric_cols = [
        c for c in df.columns if c != id_column and pd.api.types.is_numeric_dtype(df[c])
    ]
    encoded = pd.get_dummies(df, dummy_na=True, dtype=np.uint8)
    ohe_cols = [c for c in encoded.columns if c not in df.columns]

    agg_spec: dict[str, list[str]] = {c: list(numeric_aggs) for c in numeric_cols}
    agg_spec.update({c: list(categorical_aggs) for c in ohe_cols})

    logger.info(
        "Aggregating %s: %d numeric + %d one-hot columns -> %d features",
        prefix,
        len(numeric_cols),
        len(ohe_cols),
        len(numeric_cols) * len(numeric_aggs) + len(ohe_cols) * len(categorical_aggs),
    )

    aggregated = encoded.groupby(id_column).agg(agg_spec)
    aggregated.columns = _flatten(aggregated.columns, prefix)

    del encoded
    gc.collect()
    return aggregated


def aggregate_bureau_balance(
    bureau: pd.DataFrame,
    bureau_balance: pd.DataFrame,
    *,
    prefix: str = "BB_",
) -> pd.DataFrame:
    """Fold monthly ``bureau_balance`` history into the ``bureau`` table.

    ``bureau_balance`` is keyed on ``SK_ID_BUREAU`` (not ``SK_ID_CURR``), so it
    must be aggregated to the credit level and merged into ``bureau`` before
    ``bureau`` itself is aggregated to the applicant level.
    """
    if "SK_ID_BUREAU" not in bureau_balance.columns:
        raise KeyError("bureau_balance must contain SK_ID_BUREAU")

    encoded = pd.get_dummies(bureau_balance, dummy_na=True, dtype=np.uint8)
    agg_spec: dict[str, list[str]] = {}
    for col in encoded.columns:
        if col == "SK_ID_BUREAU":
            continue
        agg_spec[col] = (
            ["min", "max", "mean", "size"] if col == "MONTHS_BALANCE" else ["mean", "sum"]
        )

    aggregated = encoded.groupby("SK_ID_BUREAU").agg(agg_spec)
    aggregated.columns = _flatten(aggregated.columns, prefix)

    merged = bureau.merge(aggregated, on="SK_ID_BUREAU", how="left")
    logger.info(
        "Merged bureau_balance into bureau: %d -> %d columns", bureau.shape[1], merged.shape[1]
    )
    del encoded, aggregated
    gc.collect()
    return merged


def installments_domain_features(
    installments: pd.DataFrame, *, prefix: str = "INST_"
) -> pd.DataFrame:
    """Hand-built repayment-behaviour features from ``installments_payments``.

    These proved to be among the strongest features in the baseline, so they are
    computed explicitly rather than left to the generic aggregation.
    """
    df = installments.copy()

    df["LATE_PAYMENT"] = (df["DAYS_ENTRY_PAYMENT"] > df["DAYS_INSTALMENT"]).astype(np.uint8)
    df["SHORT_PAYMENT"] = (df["AMT_PAYMENT"] < df["AMT_INSTALMENT"]).astype(np.uint8)
    # How many days early/late, and how much of the instalment was actually paid.
    df["DAYS_LATE"] = df["DAYS_ENTRY_PAYMENT"] - df["DAYS_INSTALMENT"]
    df["PAYMENT_RATIO"] = df["AMT_PAYMENT"] / df["AMT_INSTALMENT"].replace(0, np.nan)
    df["PAYMENT_DIFF"] = df["AMT_INSTALMENT"] - df["AMT_PAYMENT"]

    spec = {
        "LATE_PAYMENT": ["mean", "sum"],
        "SHORT_PAYMENT": ["mean", "sum"],
        "DAYS_LATE": ["max", "mean"],
        "PAYMENT_RATIO": ["min", "mean"],
        "PAYMENT_DIFF": ["max", "mean", "sum"],
    }
    aggregated = df.groupby(ID_COLUMN).agg(spec)
    aggregated.columns = _flatten(aggregated.columns, prefix)

    del df
    gc.collect()
    return aggregated


def add_application_domain_features(app: pd.DataFrame) -> pd.DataFrame:
    """Add ratio features to the application table.

    Credit-risk signal lives in ratios (burden relative to income) far more than
    in the raw amounts.
    """
    app = app.copy()

    # 365243 is a sentinel for "never employed"; NaN is the honest encoding.
    if "DAYS_EMPLOYED" in app.columns:
        app["DAYS_EMPLOYED_ANOMALY"] = (app["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).astype(
            np.uint8
        )
        app["DAYS_EMPLOYED"] = app["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_SENTINEL, np.nan)

    def _safe_div(numerator: str, denominator: str) -> pd.Series | None:
        if numerator not in app.columns or denominator not in app.columns:
            return None
        return app[numerator] / app[denominator].replace(0, np.nan)

    derived = {
        "CREDIT_INCOME_RATIO": _safe_div("AMT_CREDIT", "AMT_INCOME_TOTAL"),
        "ANNUITY_INCOME_RATIO": _safe_div("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
        "CREDIT_TERM": _safe_div("AMT_ANNUITY", "AMT_CREDIT"),
        "GOODS_CREDIT_RATIO": _safe_div("AMT_GOODS_PRICE", "AMT_CREDIT"),
        "EMPLOYED_BIRTH_RATIO": _safe_div("DAYS_EMPLOYED", "DAYS_BIRTH"),
        "INCOME_PER_PERSON": _safe_div("AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"),
    }
    for name, series in derived.items():
        if series is not None:
            app[name] = series.astype(np.float32)

    ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in app.columns]
    if ext_cols:
        # The external credit scores are the single strongest block of features.
        app["EXT_SOURCE_MEAN"] = app[ext_cols].mean(axis=1).astype(np.float32)
        app["EXT_SOURCE_STD"] = app[ext_cols].std(axis=1).astype(np.float32)
        app["EXT_SOURCE_MIN"] = app[ext_cols].min(axis=1).astype(np.float32)
        app["EXT_SOURCE_MAX"] = app[ext_cols].max(axis=1).astype(np.float32)

    return app


def compute_aggregate_blocks(
    tables: dict[str, pd.DataFrame],
    *,
    table_specs: dict[str, dict] | None = None,
    use_bureau_balance: bool = True,
    use_installment_domain: bool = True,
) -> dict[str, pd.DataFrame]:
    """Aggregate every historical table once, keyed by block name.

    The blocks depend only on the history tables, not on which application table
    they will be joined to, so they are computed once and merged onto both train
    and test. The notebook recomputed all of them per application table.
    """
    table_specs = table_specs or {}
    blocks: dict[str, pd.DataFrame] = {}

    bureau = tables.get("bureau")
    if bureau is not None and use_bureau_balance and "bureau_balance" in tables:
        bureau = aggregate_bureau_balance(bureau, tables["bureau_balance"])

    level_1 = {
        "bureau": bureau,
        "previous_application": tables.get("previous_application"),
        "POS_CASH_balance": tables.get("POS_CASH_balance"),
        "credit_card_balance": tables.get("credit_card_balance"),
        "installments_payments": tables.get("installments_payments"),
    }

    for name, table in level_1.items():
        if table is None:
            logger.warning("Table %s missing; skipping its aggregation", name)
            continue
        spec = table_specs.get(name, {})
        blocks[name] = aggregate_table(
            table,
            prefix=spec.get("prefix", default_prefix(name)),
            numeric_aggs=tuple(spec.get("numeric_aggs", ("min", "max", "mean", "sum"))),
            categorical_aggs=tuple(spec.get("categorical_aggs", ("mean", "sum"))),
        )
        gc.collect()

    if use_installment_domain and tables.get("installments_payments") is not None:
        blocks["installments_domain"] = installments_domain_features(
            tables["installments_payments"]
        )
        gc.collect()

    return blocks


def merge_blocks(application: pd.DataFrame, blocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Left-join precomputed aggregate blocks onto an application table."""
    frame = add_application_domain_features(application)
    logger.info("Application frame: %s", frame.shape)

    for name, block in blocks.items():
        frame = frame.merge(block, on=ID_COLUMN, how="left")
        logger.debug("Merged %s -> %s", name, frame.shape)

    # Merging many wide blocks leaves the frame heavily fragmented.
    frame = frame.copy()
    gc.collect()
    logger.info("Final feature frame: %s", frame.shape)
    return frame


def build_feature_frame(
    application: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    table_specs: dict[str, dict] | None = None,
    use_bureau_balance: bool = True,
    use_installment_domain: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper: aggregate the history tables and merge in one call.

    Prefer :func:`compute_aggregate_blocks` + :func:`merge_blocks` when building
    both train and test frames, so the aggregation runs only once.
    """
    blocks = compute_aggregate_blocks(
        tables,
        table_specs=table_specs,
        use_bureau_balance=use_bureau_balance,
        use_installment_domain=use_installment_domain,
    )
    return merge_blocks(application, blocks)
