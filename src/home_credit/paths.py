"""Project-root discovery and the OmegaConf resolvers the config tree relies on.

``conf/paths/default.yaml`` anchors every path on ``${project_root:}`` rather
than Hydra's ``${hydra:runtime.cwd}``. The Hydra resolver only works inside a
``@hydra.main`` function, which would make the config impossible to compose from
tests or library code. This resolver works everywhere.
"""

from __future__ import annotations

import os
from pathlib import Path

from omegaconf import OmegaConf

#: Presence of this file marks the repo root.
_ROOT_MARKER = "pyproject.toml"


def find_project_root(start: str | Path | None = None) -> Path:
    """Walk up from ``start`` (default: cwd) until the root marker is found.

    ``PROJECT_ROOT`` takes precedence when set, which is how the Docker images
    point at ``/app`` without depending on the working directory.
    """
    env_root = os.environ.get("PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()

    current = Path(start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / _ROOT_MARKER).exists():
            return candidate
    return current


def config_dir() -> Path:
    """Absolute path to the Hydra config tree."""
    env_dir = os.environ.get("HC_CONFIG_DIR")
    return Path(env_dir).resolve() if env_dir else find_project_root() / "conf"


def register_resolvers() -> None:
    """Register the custom resolvers. Safe to call repeatedly."""
    if not OmegaConf.has_resolver("project_root"):
        OmegaConf.register_new_resolver("project_root", lambda: str(find_project_root()))
