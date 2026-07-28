"""Tests for the fitted preprocessor.

The first test in this file is the regression test for the defect that motivated
the whole refactor: the notebook pipeline called ``cat.codes`` separately on the
train and test frames, so a category's integer code depended on the order rows
happened to appear in. Anything that reintroduces per-frame category derivation
will fail ``test_category_codes_are_identical_across_frames``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from home_credit.features.preprocessor import CreditPreprocessor, sanitize_column_names


@pytest.fixture
def train_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 600
    frame = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(n),
            "TARGET": rng.integers(0, 2, n),
            "num_a": rng.normal(size=n),
            "num_b": rng.normal(size=n),
            "constant": 3.0,
            # Sparse but genuinely varying, so it is dropped by the missing-rate
            # rule rather than by the constant-column rule.
            "mostly_null": np.where(rng.random(n) < 0.95, np.nan, rng.normal(size=n)),
            "category col": rng.choice(["alpha", "beta", "gamma"], n),
            "weird-name!": rng.normal(size=n),
        }
    )
    frame["perfectly_correlated"] = frame["num_a"] * 3.0 + 0.5
    return frame


def test_category_codes_are_identical_across_frames(train_frame):
    """The same category string must map to the same code in every frame.

    In the test frame below the categories appear in the opposite order to the
    training frame. Deriving codes per-frame -- as the notebook did -- would
    assign 'gamma' a different integer here than it got during training.
    """
    preprocessor = CreditPreprocessor().fit(train_frame)

    reversed_order = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(1000, 1006),
            "num_a": np.arange(6, dtype=float),
            "num_b": np.arange(6, dtype=float),
            "constant": 3.0,
            "mostly_null": np.nan,
            "category col": ["gamma", "gamma", "beta", "beta", "alpha", "alpha"],
            "weird-name!": np.arange(6, dtype=float),
            "perfectly_correlated": np.arange(6, dtype=float),
        }
    )

    train_out = preprocessor.transform(train_frame)
    test_out = preprocessor.transform(reversed_order)

    column = "category_col"
    train_map = dict(zip(train_out[column].astype(str), train_out[column].cat.codes, strict=True))
    test_map = dict(zip(test_out[column].astype(str), test_out[column].cat.codes, strict=True))

    shared = set(train_map) & set(test_map) - {"nan"}
    assert shared, "expected overlapping categories between the two frames"
    for value in shared:
        assert train_map[value] == test_map[value], (
            f"category {value!r} encoded as {train_map[value]} in train but "
            f"{test_map[value]} in test -- per-frame code derivation has returned"
        )


def test_transform_output_is_column_stable(train_frame):
    preprocessor = CreditPreprocessor().fit(train_frame)
    train_out = preprocessor.transform(train_frame)

    # A frame missing columns and carrying extra ones must still line up.
    partial = train_frame.drop(columns=["num_b"]).assign(unexpected=1.0)
    partial_out = preprocessor.transform(partial)

    assert list(train_out.columns) == preprocessor.feature_names_
    assert list(partial_out.columns) == preprocessor.feature_names_
    assert partial_out["num_b"].isna().all()
    assert "unexpected" not in partial_out.columns


def test_unseen_category_becomes_missing(train_frame):
    preprocessor = CreditPreprocessor().fit(train_frame)
    unseen = train_frame.head(3).copy()
    unseen["category col"] = "a-category-never-seen"

    out = preprocessor.transform(unseen)
    assert out["category_col"].isna().all()
    assert (out["category_col"].cat.codes == -1).all()


def test_drops_missing_constant_and_correlated(train_frame):
    preprocessor = CreditPreprocessor(missing_threshold=75.0, corr_threshold=0.95).fit(train_frame)

    assert "mostly_null" in preprocessor.dropped_missing_
    assert "constant" in preprocessor.dropped_constant_
    assert "perfectly_correlated" in preprocessor.dropped_correlated_
    # The survivor of a correlated pair is kept, not both dropped.
    assert "num_a" in preprocessor.feature_names_


def test_id_and_target_are_never_features(train_frame):
    preprocessor = CreditPreprocessor().fit(train_frame)
    assert "SK_ID_CURR" not in preprocessor.feature_names_
    assert "TARGET" not in preprocessor.feature_names_

    out = preprocessor.transform(train_frame)
    assert "TARGET" not in out.columns


def test_threshold_changes_alter_the_kept_columns(train_frame):
    strict = CreditPreprocessor(missing_threshold=1.0).fit(train_frame)
    lenient = CreditPreprocessor(missing_threshold=99.9).fit(train_frame)
    assert len(strict.feature_names_) < len(lenient.feature_names_)


def test_sanitize_disambiguates_colliding_names():
    """Naive substitution would collapse these three onto one name."""
    mapping = sanitize_column_names(["A-B", "A_B", "A.B"])
    assert len(set(mapping.values())) == 3


def test_roundtrip_through_disk_preserves_encoding(train_frame, tmp_path):
    preprocessor = CreditPreprocessor().fit(train_frame)
    before = preprocessor.transform(train_frame)

    path = preprocessor.save(tmp_path / "preprocessor.joblib")
    reloaded = CreditPreprocessor.load(path)
    after = reloaded.transform(train_frame)

    pd.testing.assert_frame_equal(before, after)


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError, match="must be fitted"):
        CreditPreprocessor().transform(pd.DataFrame({"a": [1]}))
