"""Pandera data contracts enforced at the pipeline boundaries.

Without these, a renamed or re-typed upstream column does not raise -- it
propagates into an aggregation, produces an all-null feature, gets silently
dropped by the missing-rate filter, and shows up only as an unexplained drop in
AUC weeks later. Failing loudly at the boundary is much cheaper.
"""

from __future__ import annotations

import logging

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

logger = logging.getLogger(__name__)

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"


def application_schema(*, with_target: bool) -> DataFrameSchema:
    """Contract for ``application_train`` / ``application_test``."""
    columns = {
        ID_COLUMN: Column(int, unique=True, nullable=False),
        "NAME_CONTRACT_TYPE": Column(str, nullable=False, coerce=True),
        "CODE_GENDER": Column(str, nullable=False, coerce=True),
        "AMT_INCOME_TOTAL": Column(float, Check.gt(0), nullable=False, coerce=True),
        "AMT_CREDIT": Column(float, Check.gt(0), nullable=False, coerce=True),
        "AMT_ANNUITY": Column(float, Check.gt(0), nullable=True, coerce=True),
        # Stored as days before the application, hence negative.
        "DAYS_BIRTH": Column(int, Check.lt(0), nullable=False, coerce=True),
        "DAYS_EMPLOYED": Column(float, nullable=True, coerce=True),
        # The external credit scores are the model's strongest signal; a change
        # in their range is worth failing over.
        "EXT_SOURCE_2": Column(float, Check.in_range(0, 1), nullable=True, coerce=True),
    }
    if with_target:
        columns[TARGET_COLUMN] = Column(int, Check.isin([0, 1]), nullable=False, coerce=True)

    return DataFrameSchema(columns, strict=False, coerce=True, name="application")


def bureau_schema() -> DataFrameSchema:
    return DataFrameSchema(
        {
            ID_COLUMN: Column(int, nullable=False),
            "SK_ID_BUREAU": Column(int, nullable=False),
            "CREDIT_ACTIVE": Column(str, nullable=False, coerce=True),
        },
        strict=False,
        coerce=True,
        name="bureau",
    )


def installments_schema() -> DataFrameSchema:
    return DataFrameSchema(
        {
            ID_COLUMN: Column(int, nullable=False),
            "AMT_INSTALMENT": Column(float, nullable=True, coerce=True),
            "AMT_PAYMENT": Column(float, nullable=True, coerce=True),
            "DAYS_INSTALMENT": Column(float, nullable=True, coerce=True),
            "DAYS_ENTRY_PAYMENT": Column(float, nullable=True, coerce=True),
        },
        strict=False,
        coerce=True,
        name="installments_payments",
    )


def feature_frame_schema(*, with_target: bool) -> DataFrameSchema:
    """Contract for the merged frame handed to the model."""
    columns = {ID_COLUMN: Column(int, unique=True, nullable=False)}
    if with_target:
        columns[TARGET_COLUMN] = Column(int, Check.isin([0, 1]), nullable=False, coerce=True)
    return DataFrameSchema(columns, strict=False, coerce=True, name="feature_frame")


RAW_SCHEMAS = {
    "application_train": lambda: application_schema(with_target=True),
    "application_test": lambda: application_schema(with_target=False),
    "bureau": bureau_schema,
    "installments_payments": installments_schema,
}


def validate(df: pd.DataFrame, schema: DataFrameSchema, *, lazy: bool = True) -> pd.DataFrame:
    """Validate, re-raising with a readable summary of every failure."""
    try:
        return schema.validate(df, lazy=lazy)
    except pa.errors.SchemaErrors as exc:
        failures = exc.failure_cases[["schema_context", "column", "check", "failure_case"]]
        logger.error("Schema %r failed:\n%s", schema.name, failures.head(25).to_string(index=False))
        raise


def check_feature_frame(
    df: pd.DataFrame, *, with_target: bool, max_null_share: float = 0.999
) -> dict:
    """Structural checks that a column-level schema cannot express."""
    issues: list[str] = []

    null_share = df.isna().mean()
    fully_null = sorted(null_share[null_share > max_null_share].index)
    if fully_null:
        issues.append(f"{len(fully_null)} columns are effectively all-null, e.g. {fully_null[:5]}")

    if df[ID_COLUMN].duplicated().any():
        issues.append(f"{int(df[ID_COLUMN].duplicated().sum())} duplicate {ID_COLUMN} values")

    if with_target and TARGET_COLUMN in df.columns:
        rate = float(df[TARGET_COLUMN].mean())
        # The competition's default rate is ~8%; a large move means the label
        # changed meaning or the join went wrong.
        if not 0.02 <= rate <= 0.25:
            issues.append(f"target rate {rate:.4f} is outside the expected 2%-25% band")

    return {
        "rows": len(df),
        "columns": int(df.shape[1]),
        "fully_null_columns": len(fully_null),
        "issues": issues,
    }
