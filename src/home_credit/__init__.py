"""Home Credit Default Risk: data preparation, training and serving."""

from home_credit.paths import config_dir, find_project_root, register_resolvers

# The config tree uses ${project_root:}, so the resolver must exist before any
# config is composed. Importing the package is enough to guarantee that.
register_resolvers()

__all__ = ["config_dir", "find_project_root", "register_resolvers"]
__version__ = "0.1.0"
