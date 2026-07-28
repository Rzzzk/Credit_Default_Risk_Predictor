"""Generate a miniature stand-in for the Home Credit dataset.

The real data is 2.5 GB and DVC-tracked, so CI and the test suite build their
own version instead: same table names, column names, dtypes and quirks (the
``DAYS_EMPLOYED`` sentinel, negative day offsets, an ~8% default rate), a few
hundred rows each. The target is made genuinely learnable from the EXT_SOURCE
columns so that AUC-based assertions mean something.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DAYS_EMPLOYED_SENTINEL = 365243

CONTRACT_TYPES = ["Cash loans", "Revolving loans"]
GENDERS = ["M", "F"]
EDUCATION = ["Higher education", "Secondary / secondary special", "Incomplete higher"]
ORGANIZATIONS = ["Business Entity Type 3", "Self-employed", "Kindergarten", "XNA"]
INCOME_TYPES = ["Working", "Commercial associate", "Pensioner", "State servant"]


def make_application(
    rng: np.random.Generator, ids: np.ndarray, *, with_target: bool
) -> pd.DataFrame:
    n = len(ids)
    frame = pd.DataFrame(
        {
            "SK_ID_CURR": ids,
            "NAME_CONTRACT_TYPE": rng.choice(CONTRACT_TYPES, n),
            "CODE_GENDER": rng.choice(GENDERS, n),
            "FLAG_OWN_CAR": rng.choice(["Y", "N"], n),
            "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n),
            "CNT_CHILDREN": rng.integers(0, 4, n),
            "AMT_INCOME_TOTAL": rng.uniform(50_000, 400_000, n),
            "AMT_CREDIT": rng.uniform(100_000, 1_500_000, n),
            "AMT_ANNUITY": rng.uniform(5_000, 60_000, n),
            "AMT_GOODS_PRICE": rng.uniform(90_000, 1_400_000, n),
            "NAME_INCOME_TYPE": rng.choice(INCOME_TYPES, n),
            "NAME_EDUCATION_TYPE": rng.choice(EDUCATION, n),
            "ORGANIZATION_TYPE": rng.choice(ORGANIZATIONS, n),
            "OCCUPATION_TYPE": rng.choice(["Laborers", "Sales staff", "Core staff"], n),
            "CNT_FAM_MEMBERS": rng.integers(1, 5, n).astype(float),
            "DAYS_BIRTH": -rng.integers(7_000, 25_000, n),
            "DAYS_EMPLOYED": -rng.integers(100, 12_000, n).astype(float),
            "DAYS_REGISTRATION": -rng.uniform(100, 15_000, n),
            "DAYS_ID_PUBLISH": -rng.integers(100, 6_000, n),
            "REGION_POPULATION_RELATIVE": rng.uniform(0.001, 0.07, n),
            "REGION_RATING_CLIENT": rng.integers(1, 4, n),
            "EXT_SOURCE_1": rng.uniform(0, 1, n),
            "EXT_SOURCE_2": rng.uniform(0, 1, n),
            "EXT_SOURCE_3": rng.uniform(0, 1, n),
            # Mostly missing, to exercise the missing-rate drop rule.
            "OWN_CAR_AGE": np.where(rng.random(n) < 0.92, np.nan, rng.uniform(0, 30, n)),
        }
    )
    frame.loc[rng.random(n) < 0.18, "DAYS_EMPLOYED"] = DAYS_EMPLOYED_SENTINEL

    if with_target:
        logit = -2.6 - 2.0 * (frame["EXT_SOURCE_2"] - 0.5) - 1.4 * (frame["EXT_SOURCE_3"] - 0.5)
        frame["TARGET"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return frame


def make_bureau(rng: np.random.Generator, ids: np.ndarray) -> pd.DataFrame:
    rows = rng.choice(ids, size=len(ids) * 2)
    return pd.DataFrame(
        {
            "SK_ID_CURR": rows,
            "SK_ID_BUREAU": np.arange(500_000, 500_000 + len(rows)),
            "CREDIT_ACTIVE": rng.choice(["Active", "Closed", "Sold"], len(rows)),
            "CREDIT_CURRENCY": rng.choice(["currency 1", "currency 2"], len(rows)),
            "CREDIT_TYPE": rng.choice(["Consumer credit", "Credit card", "Car loan"], len(rows)),
            "DAYS_CREDIT": -rng.integers(1, 2_900, len(rows)).astype(float),
            "AMT_CREDIT_SUM": rng.uniform(0, 900_000, len(rows)),
            "AMT_CREDIT_SUM_DEBT": rng.uniform(0, 400_000, len(rows)),
        }
    )


def make_bureau_balance(rng: np.random.Generator, bureau: pd.DataFrame) -> pd.DataFrame:
    credits = rng.choice(bureau["SK_ID_BUREAU"].to_numpy(), size=len(bureau) * 3)
    return pd.DataFrame(
        {
            "SK_ID_BUREAU": credits,
            "MONTHS_BALANCE": -rng.integers(0, 60, len(credits)).astype(float),
            "STATUS": rng.choice(["C", "0", "1", "X"], len(credits)),
        }
    )


def make_previous_application(rng: np.random.Generator, ids: np.ndarray) -> pd.DataFrame:
    rows = rng.choice(ids, size=len(ids) * 2)
    return pd.DataFrame(
        {
            "SK_ID_CURR": rows,
            "SK_ID_PREV": np.arange(1_000_000, 1_000_000 + len(rows)),
            "NAME_CONTRACT_STATUS": rng.choice(["Approved", "Refused", "Canceled"], len(rows)),
            "NAME_CONTRACT_TYPE": rng.choice(CONTRACT_TYPES, len(rows)),
            "NAME_CLIENT_TYPE": rng.choice(["New", "Repeater", "Refreshed"], len(rows)),
            "AMT_APPLICATION": rng.uniform(0, 800_000, len(rows)),
            "AMT_CREDIT": rng.uniform(0, 800_000, len(rows)),
            "DAYS_DECISION": -rng.uniform(1, 2_900, len(rows)),
        }
    )


def make_installments(rng: np.random.Generator, ids: np.ndarray) -> pd.DataFrame:
    rows = rng.choice(ids, size=len(ids) * 4)
    instalment = rng.uniform(1_000, 40_000, len(rows))
    return pd.DataFrame(
        {
            "SK_ID_CURR": rows,
            "SK_ID_PREV": rng.integers(1_000_000, 1_100_000, len(rows)),
            "NUM_INSTALMENT_NUMBER": rng.integers(1, 30, len(rows)),
            "AMT_INSTALMENT": instalment,
            "AMT_PAYMENT": instalment * rng.uniform(0.7, 1.1, len(rows)),
            "DAYS_INSTALMENT": -rng.uniform(10, 2_000, len(rows)),
            "DAYS_ENTRY_PAYMENT": -rng.uniform(10, 2_000, len(rows)),
        }
    )


def make_pos_cash(rng: np.random.Generator, ids: np.ndarray) -> pd.DataFrame:
    rows = rng.choice(ids, size=len(ids) * 3)
    return pd.DataFrame(
        {
            "SK_ID_CURR": rows,
            "SK_ID_PREV": rng.integers(1_000_000, 1_100_000, len(rows)),
            "MONTHS_BALANCE": -rng.integers(0, 60, len(rows)).astype(float),
            "CNT_INSTALMENT": rng.uniform(6, 60, len(rows)),
            "NAME_CONTRACT_STATUS": rng.choice(["Active", "Completed", "Signed"], len(rows)),
            "SK_DPD": rng.integers(0, 10, len(rows)),
        }
    )


def make_credit_card(rng: np.random.Generator, ids: np.ndarray) -> pd.DataFrame:
    rows = rng.choice(ids, size=len(ids) * 2)
    return pd.DataFrame(
        {
            "SK_ID_CURR": rows,
            "SK_ID_PREV": rng.integers(1_000_000, 1_100_000, len(rows)),
            "MONTHS_BALANCE": -rng.integers(0, 60, len(rows)).astype(float),
            "AMT_BALANCE": rng.uniform(0, 200_000, len(rows)),
            "AMT_CREDIT_LIMIT_ACTUAL": rng.uniform(10_000, 300_000, len(rows)),
            "NAME_CONTRACT_STATUS": rng.choice(["Active", "Completed"], len(rows)),
            "SK_DPD": rng.integers(0, 10, len(rows)),
        }
    )


def generate_dataset(
    n_train: int = 800, n_test: int = 200, seed: int = 7
) -> dict[str, pd.DataFrame]:
    """Build every raw table, keyed by the name the pipeline expects."""
    rng = np.random.default_rng(seed)

    train_ids = np.arange(100_001, 100_001 + n_train)
    test_ids = np.arange(int(train_ids[-1]) + 1, int(train_ids[-1]) + 1 + n_test)
    all_ids = np.concatenate([train_ids, test_ids])

    bureau = make_bureau(rng, all_ids)
    return {
        "application_train": make_application(rng, train_ids, with_target=True),
        "application_test": make_application(rng, test_ids, with_target=False),
        "bureau": bureau,
        "bureau_balance": make_bureau_balance(rng, bureau),
        "previous_application": make_previous_application(rng, all_ids),
        "installments_payments": make_installments(rng, all_ids),
        "POS_CASH_balance": make_pos_cash(rng, all_ids),
        "credit_card_balance": make_credit_card(rng, all_ids),
    }


def write_dataset(output_dir: str | Path, **kwargs) -> Path:
    """Write the generated tables as CSVs, mirroring ``data/raw``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, frame in generate_dataset(**kwargs).items():
        path = output_dir / f"{name}.csv"
        frame.to_csv(path, index=False)
        logger.info("Wrote %s (%d rows)", path, len(frame))
    return output_dir
