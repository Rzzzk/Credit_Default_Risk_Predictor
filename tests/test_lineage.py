"""Tests for the run-lineage helpers.

A registered model that cannot be traced back to the code and data that produced
it is not auditable. These tags are the only link, so a silent failure to read
them is worth a test: the first version of ``data_revision`` scanned for a line
starting with ``md5:``, but the hash sits under a YAML list item (``- md5:``),
so it always returned None and every run was tagged with no data version.
"""

from __future__ import annotations

import textwrap

from home_credit.pipelines._common import data_revision, flatten_config


def _write_dvc_file(root, body: str) -> None:
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data" / "raw.dvc").write_text(textwrap.dedent(body))


def test_data_revision_reads_the_hash_from_a_real_dvc_file(tmp_path):
    _write_dvc_file(
        tmp_path,
        """\
        outs:
        - md5: d6db491b0e4f05ec544e7473f3f33edb.dir
          size: 2684261617
          nfiles: 11
          hash: md5
          path: raw
        """,
    )
    assert data_revision(tmp_path) == "d6db491b0e4f05ec544e7473f3f33edb.dir"


def test_data_revision_is_none_without_a_dvc_file(tmp_path):
    assert data_revision(tmp_path) is None


def test_data_revision_survives_a_malformed_file(tmp_path):
    """A broken pointer must not take down a training run."""
    _write_dvc_file(tmp_path, "outs: [this is: not: valid: yaml\n")
    assert data_revision(tmp_path) is None


def test_flatten_config_produces_loggable_scalars():
    flat = flatten_config(
        {
            "model": {"name": "lightgbm", "estimator": {"learning_rate": 0.03}},
            "data": {"tables": ["bureau", "previous_application"]},
        }
    )
    assert flat["model.name"] == "lightgbm"
    assert flat["model.estimator.learning_rate"] == 0.03
    # Lists collapse to a string so MLflow can store them as a param.
    assert flat["data.tables"] == "bureau,previous_application"
