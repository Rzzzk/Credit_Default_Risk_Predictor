"""Shared fixtures.

The tables come from :mod:`home_credit.data.synthetic`, the same generator CI
uses for its pipeline smoke test -- so the fixtures and the smoke run cannot
drift apart.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from home_credit.data.synthetic import generate_dataset

N_TRAIN = 400
N_TEST = 120
SEED = 7


@pytest.fixture(scope="session")
def dataset() -> dict[str, pd.DataFrame]:
    return generate_dataset(n_train=N_TRAIN, n_test=N_TEST, seed=SEED)


@pytest.fixture(scope="session")
def application_train(dataset) -> pd.DataFrame:
    return dataset["application_train"]


@pytest.fixture(scope="session")
def application_test(dataset) -> pd.DataFrame:
    return dataset["application_test"]


@pytest.fixture(scope="session")
def bureau(dataset) -> pd.DataFrame:
    return dataset["bureau"]


@pytest.fixture(scope="session")
def bureau_balance(dataset) -> pd.DataFrame:
    return dataset["bureau_balance"]


@pytest.fixture(scope="session")
def previous_application(dataset) -> pd.DataFrame:
    return dataset["previous_application"]


@pytest.fixture(scope="session")
def installments_payments(dataset) -> pd.DataFrame:
    return dataset["installments_payments"]


@pytest.fixture(scope="session")
def raw_tables(dataset) -> dict[str, pd.DataFrame]:
    """The history tables, as ``compute_aggregate_blocks`` expects them."""
    return {
        name: frame
        for name, frame in dataset.items()
        if name not in {"application_train", "application_test"}
    }


@pytest.fixture(scope="session")
def train_ids(application_train) -> np.ndarray:
    return application_train["SK_ID_CURR"].to_numpy()


@pytest.fixture(scope="session")
def test_ids(application_test) -> np.ndarray:
    return application_test["SK_ID_CURR"].to_numpy()
