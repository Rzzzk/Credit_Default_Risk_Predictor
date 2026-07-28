"""Config loading for the API.

Uvicorn owns the process entrypoint, so the service cannot be wrapped in
``@hydra.main`` the way the pipelines are. The Hydra compose API gives the same
resolved config object, with overrides available through ``HC_SERVING_OVERRIDES``
(comma-separated, e.g. ``serving.explain.enabled=false,mlflow.tracking_uri=...``).
"""

from __future__ import annotations

import logging
import os

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

import home_credit  # noqa: F401 - registers the ${project_root:} resolver
from home_credit.paths import config_dir

logger = logging.getLogger(__name__)

OVERRIDES_ENV = "HC_SERVING_OVERRIDES"


def load_serving_config(overrides: list[str] | None = None) -> DictConfig:
    """Compose the project config for the running service."""
    if overrides is None:
        raw = os.environ.get(OVERRIDES_ENV, "")
        overrides = [o.strip() for o in raw.split(",") if o.strip()]

    with initialize_config_dir(config_dir=str(config_dir()), version_base="1.3"):
        cfg = compose(config_name="config", overrides=overrides)

    if overrides:
        logger.info("Serving config overrides: %s", overrides)
    return cfg
