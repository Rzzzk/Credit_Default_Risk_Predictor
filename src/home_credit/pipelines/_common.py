"""Shared plumbing for the Hydra pipeline entrypoints."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
import yaml
from omegaconf import DictConfig, OmegaConf

from home_credit.paths import config_dir

logger = logging.getLogger(__name__)

#: Absolute so the entrypoints work from an installed wheel too, where the
#: `conf/` tree is copied next to the package rather than three levels up.
CONFIG_DIR = str(config_dir())


def entrypoint(func):
    """Decorate a ``main(cfg)`` function as a Hydra entrypoint."""
    return hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="config")(func)


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def git_revision() -> str | None:
    """Current commit SHA, so every model can be traced back to its code."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
            or None
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def data_revision(root: str | Path) -> str | None:
    """MD5 of the DVC-tracked raw data, pinning the exact inputs used.

    The hash lives under a YAML list item (``outs: - md5: ...``), so this parses
    the file rather than scanning for a line prefix.
    """
    dvc_file = Path(root) / "data" / "raw.dvc"
    if not dvc_file.exists():
        return None
    try:
        spec = yaml.safe_load(dvc_file.read_text()) or {}
        outs = spec.get("outs") or []
        return next((str(out["md5"]) for out in outs if out.get("md5")), None)
    except (yaml.YAMLError, AttributeError, TypeError) as exc:
        logger.warning("Could not read the data revision from %s: %s", dvc_file, exc)
        return None


def flatten_config(cfg: DictConfig | dict, prefix: str = "", sep: str = ".") -> dict[str, Any]:
    """Flatten a nested config into MLflow-loggable ``key -> scalar`` pairs."""
    if isinstance(cfg, DictConfig):
        cfg = OmegaConf.to_container(cfg, resolve=True)

    flat: dict[str, Any] = {}
    if isinstance(cfg, dict):
        for key, value in cfg.items():
            flat.update(flatten_config(value, f"{prefix}{sep}{key}" if prefix else str(key), sep))
    elif isinstance(cfg, list):
        flat[prefix] = ",".join(map(str, cfg))
    else:
        flat[prefix] = cfg
    return flat


def read_parquet(path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the upstream pipeline stage (`dvc repro`) first."
        )
    return pd.read_parquet(path, columns=columns, engine="pyarrow")


def write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", index=False)
    logger.info("Wrote %s rows x %s cols -> %s", f"{len(df):,}", df.shape[1], path)
    return path
