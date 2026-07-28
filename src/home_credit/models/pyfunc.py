"""The deployable model artifact.

One :class:`CreditRiskModel` bundles the fitted preprocessor, the fold ensemble,
the probability calibrator and the decision policy. The online API and the batch
job both load *this* object, so there is no way for the transform used at
training time to drift away from the one used at serving time.

Input contract: the raw merged feature frame produced by
``home_credit.pipelines.build_features`` (application columns + aggregates).
The preprocessor lives inside the model, so callers never apply it themselves.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd

from home_credit.features.preprocessor import CreditPreprocessor
from home_credit.models.estimator import predict_fold_ensemble
from home_credit.models.metrics import DecisionPolicy, apply_calibrator

logger = logging.getLogger(__name__)

BUNDLE_ARTIFACT = "bundle"
BUNDLE_FILENAME = "model_bundle.joblib"


@dataclass
class ModelBundle:
    """Everything needed to turn a raw feature row into a decision."""

    preprocessor: CreditPreprocessor
    fold_models: list[Any]
    model_name: str
    categorical_support: str
    calibrator: Any | None = None
    calibration_method: str = "isotonic"
    policy: DecisionPolicy | None = None
    metadata: dict[str, Any] | None = None

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Model bundle saved to %s", path)
        return path

    @staticmethod
    def load(path: str | Path) -> ModelBundle:
        return joblib.load(Path(path))

    @property
    def feature_names(self) -> list[str]:
        return list(self.preprocessor.feature_names_)


class CreditRiskModel(mlflow.pyfunc.PythonModel):
    """MLflow wrapper around a :class:`ModelBundle`."""

    def load_context(self, context) -> None:
        self.bundle = ModelBundle.load(context.artifacts[BUNDLE_ARTIFACT])

    def _ensure_bundle(self, bundle: ModelBundle | None = None) -> ModelBundle:
        if bundle is not None:
            return bundle
        if not hasattr(self, "bundle"):
            raise RuntimeError("Model context not loaded; call load_context first.")
        return self.bundle

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None):
        """Score raw feature rows.

        Returns a frame with one row per input row and columns:

        ``score``
            Raw fold-averaged model output. Rank-equivalent to the model's own
            ordering, which is what AUC-based evaluation should use.
        ``probability``
            Calibrated probability of default -- the number a human should read.
        ``decision``
            ``approve`` / ``review`` / ``decline`` per the fitted policy.
        """
        bundle = self._ensure_bundle(getattr(self, "bundle", None))
        frame = pd.DataFrame(model_input)

        X = bundle.preprocessor.transform(frame)
        scores = predict_fold_ensemble(
            bundle.fold_models,
            X,
            categorical_support=bundle.categorical_support,
            categorical_features=bundle.preprocessor.categorical_features_,
        )
        probabilities = apply_calibrator(bundle.calibrator, scores, bundle.calibration_method)

        output = pd.DataFrame(
            {
                "score": scores,
                "probability": np.clip(probabilities, 0.0, 1.0),
            },
            index=frame.index,
        )
        if bundle.policy is not None:
            output["decision"] = [bundle.policy.decide(p) for p in output["probability"]]
        return output


def normalize_input_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce a raw feature frame to the types the served contract declares.

    Two conversions, both required for MLflow schema enforcement to survive
    real requests:

    * ``category`` -> ``object``. Memory-optimised loading leaves text columns
      as pandas categoricals, which cannot be enforced against a string schema.
      A JSON caller sends strings, so strings are the honest contract.
    * integer -> ``float64``. Python integers cannot hold NaN, so an integer
      column that is null for one applicant arrives as a float and fails
      enforcement. Declaring these as doubles up front avoids that.
    """
    frame = frame.copy()
    for col in frame.columns:
        dtype = frame[col].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            frame[col] = frame[col].astype("object")
        elif pd.api.types.is_integer_dtype(dtype):
            frame[col] = frame[col].astype("float64")
    return frame


def _relaxed_signature(input_example: pd.DataFrame, prediction: pd.DataFrame):
    """Infer a signature, then mark every input column optional.

    MLflow infers "required" for any column without nulls in the example. On a
    frame this wide most aggregate columns are legitimately null for some
    applicants, so a strict schema would reject perfectly valid requests -- and
    in fact rejects the example it was inferred from. Requiredness is not a
    useful contract here; the column *types* are.
    """
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema

    inferred = mlflow.models.infer_signature(input_example, prediction)
    relaxed = Schema(
        [ColSpec(type=spec.type, name=spec.name, required=False) for spec in inferred.inputs.inputs]
    )
    return ModelSignature(inputs=relaxed, outputs=inferred.outputs)


def log_pyfunc_model(
    bundle: ModelBundle,
    *,
    name: str = "model",
    bundle_dir: str | Path,
    input_example: pd.DataFrame | None = None,
    registered_model_name: str | None = None,
    pip_requirements: list[str] | None = None,
):
    """Persist the bundle and log it to the active MLflow run as a pyfunc model."""
    bundle_path = Path(bundle_dir) / BUNDLE_FILENAME
    bundle.save(bundle_path)

    signature = None
    if input_example is not None:
        input_example = normalize_input_frame(input_example)
        try:
            model = CreditRiskModel()
            model.bundle = bundle
            prediction = model.predict(None, input_example)
            signature = _relaxed_signature(input_example, prediction)
        except Exception as exc:
            logger.warning("Could not infer model signature: %s", exc)
            input_example = None

    return mlflow.pyfunc.log_model(
        name=name,
        python_model=CreditRiskModel(),
        artifacts={BUNDLE_ARTIFACT: str(bundle_path)},
        signature=signature,
        input_example=input_example,
        registered_model_name=registered_model_name,
        pip_requirements=pip_requirements,
    )


class LocalCreditRiskModel:
    """A local bundle behind the same ``predict(data)`` call as a loaded pyfunc.

    ``mlflow.pyfunc.load_model`` returns a ``PyFuncModel`` whose ``predict``
    takes just the data, while :class:`CreditRiskModel` is a ``PythonModel``
    whose ``predict`` also takes a context. Callers must not have to care which
    one they got, or the registry-unavailable fallback path breaks in exactly
    the situation it exists to cover.
    """

    def __init__(self, bundle: ModelBundle) -> None:
        self.bundle = bundle
        self._model = CreditRiskModel()
        self._model.bundle = bundle

    def predict(self, data: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        return self._model.predict(None, data, params)

    def unwrap_python_model(self) -> CreditRiskModel:
        """Mirror the PyFuncModel API so serving code can stay uniform."""
        return self._model


def load_local_bundle_model(bundle_path: str | Path) -> LocalCreditRiskModel:
    """Build a ready-to-predict model straight from a bundle file.

    Used by the batch job and by the API's registry fallback.
    """
    return LocalCreditRiskModel(ModelBundle.load(bundle_path))
