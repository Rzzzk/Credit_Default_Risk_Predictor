"""Feature lookup for the online path.

The model needs ~625 aggregate features per applicant, which a caller cannot
reasonably send in a request body. The feature pipeline precomputes them into a
parquet file keyed by ``SK_ID_CURR``; this loads it once at startup and serves
row lookups from memory (roughly 120 MB for the full population).

Rows are normalised to the model's declared input types at load time, so the
per-request path does no dtype work at all.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from home_credit.models.pyfunc import normalize_input_frame

logger = logging.getLogger(__name__)


class UnknownApplicantError(KeyError):
    """Raised when an id is absent from the feature store."""


class FeatureStore:
    def __init__(self, frame: pd.DataFrame, id_column: str = "SK_ID_CURR") -> None:
        if id_column not in frame.columns:
            raise ValueError(f"Feature store is missing its id column {id_column!r}")
        self.id_column = id_column
        # Normalise once here rather than per request.
        self._frame = normalize_input_frame(frame).set_index(id_column, drop=False)
        self._frame.index = self._frame.index.astype("int64")
        logger.info(
            "Feature store loaded: %s applicants x %s columns",
            f"{len(self._frame):,}",
            self._frame.shape[1],
        )

    @classmethod
    def from_parquet(cls, path: str | Path, id_column: str = "SK_ID_CURR") -> FeatureStore:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Feature store not found at {path}. Run the build_features pipeline first."
            )
        return cls(pd.read_parquet(path, engine="pyarrow"), id_column=id_column)

    def __len__(self) -> int:
        return len(self._frame)

    def __contains__(self, sk_id_curr: int) -> bool:
        return int(sk_id_curr) in self._frame.index

    def get(self, sk_id_curr: int) -> pd.DataFrame:
        """One applicant's feature row as a single-row frame."""
        return self.get_many([sk_id_curr])

    def get_many(self, ids: list[int]) -> pd.DataFrame:
        """Feature rows for several applicants, in the order requested."""
        wanted = [int(i) for i in ids]
        missing = [i for i in wanted if i not in self._frame.index]
        if missing:
            preview = ", ".join(map(str, missing[:5]))
            suffix = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
            raise UnknownApplicantError(f"Unknown applicant id(s): {preview}{suffix}")
        return self._frame.loc[wanted].reset_index(drop=True)

    @property
    def columns(self) -> list[str]:
        return list(self._frame.columns)
