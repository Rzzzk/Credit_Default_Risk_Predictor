"""Validation stage: enforce the data contracts before anything trains on them.

Runs as its own DVC stage so a contract breach stops the pipeline at the
boundary instead of surfacing as an unexplained metric regression later.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from omegaconf import DictConfig

from home_credit.data.ingest import load_raw_table
from home_credit.data.schemas import (
    RAW_SCHEMAS,
    check_feature_frame,
    feature_frame_schema,
    validate,
)
from home_credit.pipelines._common import configure_logging, entrypoint, read_parquet

logger = logging.getLogger(__name__)


@entrypoint
def main(cfg: DictConfig) -> None:
    configure_logging()
    paths, data = cfg.paths, cfg.data
    report: dict[str, dict] = {}
    failures: list[str] = []

    # -- raw tables ------------------------------------------------------
    for table, schema_factory in RAW_SCHEMAS.items():
        path = Path(paths.raw) / f"{table}.csv"
        if not path.exists():
            logger.warning("Raw table %s absent; skipping its contract", table)
            continue
        df = load_raw_table(paths.raw, table, optimise=False, nrows=data.nrows)
        try:
            validate(df, schema_factory())
            report[table] = {"status": "ok", "rows": len(df)}
        except Exception as exc:
            report[table] = {"status": "failed", "error": str(exc)[:2000]}
            failures.append(table)
        del df

    # -- engineered frames -----------------------------------------------
    for name, path, with_target in (
        ("train_features", paths.train_features, True),
        ("test_features", paths.test_features, False),
    ):
        if not Path(path).exists():
            logger.warning("%s not built yet; skipping", name)
            continue
        frame = read_parquet(path)
        try:
            validate(frame, feature_frame_schema(with_target=with_target))
            structural = check_feature_frame(frame, with_target=with_target)
            report[name] = {"status": "ok" if not structural["issues"] else "warning", **structural}
            for issue in structural["issues"]:
                logger.warning("%s: %s", name, issue)
        except Exception as exc:
            report[name] = {"status": "failed", "error": str(exc)[:2000]}
            failures.append(name)
        del frame

    output = Path(paths.reports) / "validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    logger.info("Validation report written to %s", output)

    if failures:
        logger.error("Data contracts failed for: %s", ", ".join(failures))
        sys.exit(1)
    logger.info("All data contracts satisfied.")


if __name__ == "__main__":
    main()
