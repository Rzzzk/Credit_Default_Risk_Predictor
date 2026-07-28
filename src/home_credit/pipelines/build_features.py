"""Feature pipeline: raw CSVs -> modelling frames + fitted preprocessor.

Produces, from ``data/raw``:

``train_features.parquet``
    Merged application + aggregate frame for ``application_train``, with TARGET.
``test_features.parquet``
    The same for ``application_test``.
``online_features.parquet``
    Both of the above, indexed by ``SK_ID_CURR``, for the API's lookup.
``preprocessor.joblib``
    Fitted on train only. Every downstream consumer applies *this* object.
``reference_sample.parquet``
    A sample of the training distribution, used as the drift reference.

The frames written here are the *untransformed* merged features. The
preprocessor is applied inside the model artifact, so there is exactly one place
the transform happens and the online, batch and training paths cannot diverge.
"""

from __future__ import annotations

import json
import logging

import pandas as pd
from omegaconf import DictConfig

from home_credit.data.ingest import load_raw_table, load_raw_tables
from home_credit.features.aggregate import compute_aggregate_blocks, merge_blocks
from home_credit.features.preprocessor import CreditPreprocessor
from home_credit.pipelines._common import configure_logging, entrypoint, write_parquet

logger = logging.getLogger(__name__)


@entrypoint
def main(cfg: DictConfig) -> None:
    configure_logging()
    paths, data = cfg.paths, cfg.data

    history = [t for t in data.history_tables]
    logger.info("Loading %d history tables from %s", len(history), paths.raw)
    tables = load_raw_tables(paths.raw, history, optimise=data.optimise_memory, nrows=data.nrows)

    blocks = compute_aggregate_blocks(
        tables,
        table_specs={k: dict(v) for k, v in (cfg.features.table_specs or {}).items()},
        use_bureau_balance=cfg.features.use_bureau_balance,
        use_installment_domain=cfg.features.use_installment_domain,
    )
    del tables

    frames = {}
    for split, table_name in (("train", data.application_train), ("test", data.application_test)):
        application = load_raw_table(
            paths.raw, table_name, optimise=data.optimise_memory, nrows=data.nrows
        )
        frames[split] = merge_blocks(application, blocks)
    del blocks

    train_df, test_df = frames["train"], frames["test"]

    # Fit on train only. The drop decisions and category orderings recorded here
    # are what every later transform replays.
    preprocessor = CreditPreprocessor(
        missing_threshold=cfg.preprocess.missing_threshold,
        corr_threshold=cfg.preprocess.corr_threshold,
        corr_sample_size=cfg.preprocess.corr_sample_size,
        id_column=data.id_column,
        target_column=data.target_column,
        random_state=cfg.seed,
    ).fit(train_df)
    preprocessor.save(paths.preprocessor)
    logger.info("Preprocessor: %s", json.dumps(preprocessor.summary(), indent=2))

    # The full merged frame is persisted, not the transformed one: the stored
    # parquet stays independent of the preprocess thresholds, so re-tuning
    # `missing_threshold` or `corr_threshold` never requires re-aggregating.
    write_parquet(train_df, paths.train_features)
    write_parquet(test_df, paths.test_features)

    # The online feature store must cover every id the API might be asked about,
    # so it holds the union of train and test rows (minus the label).
    train_online = train_df.drop(columns=[data.target_column], errors="ignore")
    combined = pd.concat([train_online, test_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=[data.id_column], keep="last")
    write_parquet(combined, paths.online_features)

    reference = train_df.sample(
        min(cfg.train.reference_sample_size, len(train_df)), random_state=cfg.seed
    )
    write_parquet(reference, paths.reference_sample)

    logger.info(
        "Feature pipeline complete: train=%s test=%s online=%s",
        train_df.shape,
        test_df.shape,
        combined.shape,
    )


if __name__ == "__main__":
    main()
