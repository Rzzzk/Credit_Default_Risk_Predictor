"""Tests for ingestion and the aggregation layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from home_credit.data.ingest import reduce_mem_usage
from home_credit.features.aggregate import (
    DAYS_EMPLOYED_SENTINEL,
    add_application_domain_features,
    aggregate_bureau_balance,
    aggregate_table,
    compute_aggregate_blocks,
    default_prefix,
    installments_domain_features,
    merge_blocks,
)


def test_reduce_mem_usage_preserves_values_and_shrinks():
    frame = pd.DataFrame(
        {
            "small_int": np.arange(100, dtype=np.int64),
            "float_col": np.linspace(0, 1, 100),
            "text": ["a", "b"] * 50,
        }
    )
    before_bytes = frame.memory_usage(deep=True).sum()
    before_values = frame["small_int"].tolist()

    reduced = reduce_mem_usage(frame.copy())

    assert reduced.memory_usage(deep=True).sum() < before_bytes
    assert reduced["small_int"].tolist() == before_values
    assert reduced["small_int"].dtype == np.int8
    assert reduced["float_col"].dtype == np.float32
    assert isinstance(reduced["text"].dtype, pd.CategoricalDtype)


def test_reduce_mem_usage_handles_nullable_floats():
    """A float column that is entirely NaN must not crash the downcast."""
    frame = pd.DataFrame({"all_null": [np.nan] * 10})
    reduced = reduce_mem_usage(frame)
    assert reduced["all_null"].isna().all()


def test_aggregate_table_prefixes_and_drops_secondary_ids(previous_application):
    aggregated = aggregate_table(previous_application, prefix="PREV_")

    assert aggregated.index.name == "SK_ID_CURR"
    assert all(c.startswith("PREV_") for c in aggregated.columns)
    # SK_ID_PREV is a surrogate key; aggregating it produces noise features.
    assert not any("SK_ID_PREV" in c for c in aggregated.columns)
    # One row per applicant.
    assert aggregated.index.is_unique


def test_aggregate_table_encodes_categories_as_share_and_count(previous_application):
    aggregated = aggregate_table(previous_application, prefix="PREV_")
    mean_cols = [
        c for c in aggregated.columns if "NAME_CONTRACT_STATUS" in c and c.endswith("_MEAN")
    ]
    assert mean_cols

    block = aggregated[mean_cols]
    # The per-category shares must sum to 1 for every applicant.
    assert np.allclose(block.sum(axis=1), 1.0)


def test_bureau_balance_is_actually_merged(bureau, bureau_balance):
    """The notebook claimed to fold this in but never did."""
    merged = aggregate_bureau_balance(bureau, bureau_balance)

    assert merged.shape[1] > bureau.shape[1]
    assert any(c.startswith("BB_") for c in merged.columns)
    assert len(merged) == len(bureau)


def test_installments_domain_features(installments_payments):
    features = installments_domain_features(installments_payments)

    for expected in ("INST_LATE_PAYMENT_MEAN", "INST_SHORT_PAYMENT_SUM", "INST_PAYMENT_RATIO_MIN"):
        assert expected in features.columns
    # Rates live in [0, 1].
    assert features["INST_LATE_PAYMENT_MEAN"].between(0, 1).all()


def test_days_employed_sentinel_is_neutralised(application_train):
    assert (application_train["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).any()

    enriched = add_application_domain_features(application_train)

    assert (enriched["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).sum() == 0
    assert enriched["DAYS_EMPLOYED_ANOMALY"].sum() > 0
    # Left in place the sentinel would drag the mean to ~60,000 days.
    assert enriched["DAYS_EMPLOYED"].mean() < 0


def test_application_ratios_are_finite(application_train):
    enriched = add_application_domain_features(application_train)
    for column in ("CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM", "EXT_SOURCE_MEAN"):
        assert column in enriched.columns
        assert np.isfinite(enriched[column].dropna()).all()


def test_default_prefix_matches_the_notebook_convention():
    assert default_prefix("bureau") == "BURE_"
    assert default_prefix("previous_application") == "PREV_"
    assert default_prefix("POS_CASH_balance") == "POS__"


def test_blocks_merge_onto_train_and_test_consistently(
    application_train, application_test, raw_tables
):
    """Aggregating once and merging twice must give both frames the same columns."""
    blocks = compute_aggregate_blocks(raw_tables)

    train = merge_blocks(application_train, blocks)
    test = merge_blocks(application_test, blocks)

    assert len(train) == len(application_train)
    assert len(test) == len(application_test)

    shared = set(train.columns) - {"TARGET"}
    assert shared == set(test.columns), "train and test feature spaces diverged"
    assert train["SK_ID_CURR"].is_unique
