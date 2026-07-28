# Home Credit Default Risk — Production ML Pipeline

Predicting probability of loan default on the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
dataset, built as a reproducible system rather than a notebook: DVC-versioned data
and pipeline stages, Hydra-configured training, MLflow tracking with a gated model
registry, and two deployment paths — an online API and a batch scorer.

---

## Quick start

```bash
make setup                 # uv sync + install git hooks
uv run dvc pull            # fetch the DVC-tracked raw data (2.5 GB)
make repro                 # features -> validate -> train -> evaluate -> score
make mlflow                # inspect runs at http://localhost:5000
make serve                 # prediction API at http://localhost:8000/docs
```

No data access? Everything still runs on generated data:

```bash
uv run python scripts/make_sample_data.py --rows 2000 --output data/raw
make repro
```

---

## Architecture

```
data/raw ──► build_features ──► train ──► evaluate
   (DVC)          │               │
                  │               ├──► batch_predict ──► submission.csv + drift report
                  ├──► validate   │
                  │               └──► MLflow: metrics, figures, registry
                  └──► online_features.parquet ──► FastAPI /predict
```

Five pipeline stages, each a Hydra entrypoint wired into `dvc.yaml`:

| Stage | Entrypoint | Produces |
|---|---|---|
| `build_features` | `home_credit.pipelines.build_features` | merged feature frames, fitted preprocessor, online feature store, drift reference |
| `validate` | `home_credit.pipelines.validate` | Pandera contract report |
| `train` | `home_credit.pipelines.train` | fold ensemble, calibrator, decision policy, MLflow run, registered model |
| `evaluate` | `home_credit.pipelines.evaluate` | global SHAP summary, model report |
| `batch_predict` | `home_credit.pipelines.batch_predict` | scored parquet, Kaggle submission, drift report |

Plus `home_credit.pipelines.tune` for Optuna searches (not part of the DAG — it
writes a tuned config you then train with).

### The one design decision everything rests on

The notebook version fitted its cleaning on the train frame and then re-derived
`cat.codes` independently on the test frame. Because `cat.codes` numbers
categories by the order rows happen to appear in, the same category string could
receive different integer codes in training and scoring — corrupting predictions
silently, with no error and no metric that would reveal it.

`CreditPreprocessor` fits **once** on train and stores every decision it made
(kept columns, category orderings, name mapping, feature order). It is bundled
*inside* the model artifact, so training, batch scoring and the API all replay
the identical transform. Training/serving skew is structurally impossible rather
than merely avoided. `tests/test_preprocessor.py::test_category_codes_are_identical_across_frames`
is the regression test.

The deployable artifact is one MLflow `pyfunc` wrapping
`(preprocessor, fold models, calibrator, decision policy)`. Its input is the raw
merged feature frame; it returns `score`, calibrated `probability`, and a
`decision`.

---

## Configuration (Hydra)

Every parameter lives in `conf/`. Nothing is hard-coded in the pipeline code.

```bash
# Swap the algorithm
uv run python -m home_credit.pipelines.train model=xgboost

# Change CV, thresholds, cost ratio
uv run python -m home_credit.pipelines.train cv.n_splits=10 train.threshold.false_negative_cost=20

# Tune, then train with the winner
uv run python -m home_credit.pipelines.tune model=lightgbm tune.n_trials=50
uv run python -m home_credit.pipelines.train model=lightgbm_tuned
```

| Group | Controls |
|---|---|
| `paths` | every input and output location |
| `data` | table list, id/target columns, `nrows` for sampled runs |
| `features` | per-table aggregations, bureau_balance and domain-feature switches |
| `preprocess` | missing-rate and correlation drop thresholds |
| `model` | `lightgbm` / `xgboost` / `catboost` / `logreg`, each with its hyperparameters |
| `cv` | splitter and folds |
| `train` | calibration, decision threshold and cost ratio, fairness attributes |
| `tune` | Optuna trials, pruner, per-model search spaces |
| `mlflow` | tracking URI, experiment, registry, promotion gate |
| `serving` | model URI, API keys, batch limits, explanations |
| `batch` | input/output paths, chunk size, drift thresholds |

Because DVC's `params:` point at these same YAML files, editing
`conf/preprocess/default.yaml` invalidates `build_features` and everything
downstream — and nothing else.

---

## Data versioning (DVC)

Raw data is tracked by DVC, not git; `data/raw.dvc` holds the content hash.

```bash
uv run dvc pull            # fetch data matching the current commit
uv run dvc repro           # rebuild whatever is stale
uv run dvc push            # publish data/artifacts to the remote
uv run dvc metrics show    # OOF AUC and friends from reports/metrics.json
uv run dvc dag             # print the stage graph
```

The default remote is a local directory (`~/dvc-storage`). Swap in S3/GCS/Azure
with `dvc remote add` — nothing else changes.

---

## Experiment tracking (MLflow)

Each training run logs the fully resolved config (flat params **and** a YAML
artifact), per-fold and out-of-fold metrics (AUC, Gini, PR-AUC, KS, Brier, log
loss), ROC / calibration / feature-importance / SHAP figures, the fairness
reports, the decision policy, and the model itself — tagged with the **git SHA**
and the **DVC data hash**, so any registered version traces back to exact code
and exact data.

**Promotion is gated.** A new version becomes `@champion` only if it beats the
incumbent's OOF AUC by `mlflow.promotion.min_improvement`; otherwise it is
registered as `@challenger` and production is untouched. (MLflow 3 deprecates
stages in favour of aliases.)

---

## Deployment

### Online API

```bash
make serve
curl -X POST localhost:8000/predict \
  -H 'X-API-Key: dev-local-key' -H 'Content-Type: application/json' \
  -d '{"sk_id_curr": 100001}'
```

```json
{
  "sk_id_curr": 100001,
  "probability": 0.0378,
  "score": 0.0323,
  "decision": "approve",
  "decline_threshold": 0.0909,
  "review_threshold": 0.0409,
  "model_version": "m-280a0bb1...",
  "top_features": [{"feature": "EXT_SOURCE_3", "value": 0.1595, "contribution": 0.2799}]
}
```

The modelling features are aggregates over the applicant's credit history, so
they are resolved server-side from `online_features.parquet` rather than sent in
the payload. The service loads the promoted model from the registry alias at
startup, falling back to the local bundle if the registry is unreachable.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | score one applicant, optionally with SHAP reasons |
| `POST /predict/batch` | score up to `serving.api.max_batch_size` ids |
| `GET /health` | liveness — never touches the model |
| `GET /ready` | readiness — 503 until model and feature store are loaded |
| `GET /metrics` | Prometheus counters and latency histogram |

Auth is a constant-time `X-API-Key` check. **Set `HC_API_KEYS` in any real
deployment** — the service warns loudly when serving the default dev key. Every
served prediction is appended to `reports/predictions.parquet` for post-hoc
drift and performance analysis.

### Batch

```bash
make batch                                             # score conf/batch input
make batch ARGS="batch.input_path=/data/new_apps.parquet"
```

Scores in chunks, writes `scored.parquet` plus a Kaggle-format `submission.csv`,
runs a PSI + Evidently drift check against the training reference, and logs the
run to MLflow. Exits non-zero when the drifted share exceeds
`batch.drift.fail_on_share` — predictions are still written, but flagged.

### Docker

```bash
docker compose up -d --build              # MLflow :5000 + API :8000
docker compose run --rm trainer python -m home_credit.pipelines.train
```

MLflow records artifact paths absolutely, so a model trained on the host will
not resolve inside the containers. Train through the `trainer` service for a
fully containerised lifecycle, or let the API use its local-bundle fallback —
it does so automatically and logs when it happens.

---

## Decisions, calibration and fairness

Three things a credit model needs that an AUC number does not give you:

**Calibrated probabilities.** Tree ensembles on an 8%-positive target rank well
but are badly scaled — the notebook baseline predicted ~0.4 against an 8% base
rate. An isotonic calibrator fitted on out-of-fold predictions brings the mean
predicted probability onto the observed default rate, so the number the API
returns means what a reader assumes. Kaggle submissions use the **raw** score,
since AUC is rank-based and calibration introduces ties.

**An explicit decision rule.** The decline threshold is chosen on OOF
predictions by minimising `FN_cost × false negatives + FP_cost × false
positives` (default 10:1 — a missed default costs far more than a lost
customer), not defaulted to 0.5. Applicants just below it route to manual review.

**Group fairness.** Decline rate, mean score and AUC are reported per
`CODE_GENDER` and per age band, with the approval-rate ratio logged to MLflow.
Reported, never auto-enforced — an automatic gate on a fairness metric is the
wrong call, but flying blind is worse.

---

## Development

```bash
make test          # full suite
make test-fast     # skip slow pipeline tests
make lint          # ruff check + format check
make format        # autofix
```

Tests build their own synthetic dataset (`home_credit.data.synthetic`), the same
generator CI uses, so nothing requires the real data. CI runs lint, the test
suite, a full pipeline smoke run on generated data, and an API image build.

`pre-commit` runs ruff and **nbstripout** — notebook outputs must never enter git.

### Repository layout

```
conf/                Hydra config tree — every tunable parameter
src/home_credit/
  data/              ingestion, Pandera contracts, synthetic generator
  features/          aggregation + the fitted preprocessor
  models/            factory, CV trainer, metrics/policy, pyfunc artifact
  monitoring/        drift (PSI + Evidently), fairness
  serving/           FastAPI app, feature store, auth, explanations
  tracking/          MLflow helpers, promotion gate, figures
  pipelines/         one Hydra entrypoint per DVC stage
tests/               unit, contract and API tests
docker/              API and training images
notebooks/           original exploration (01 prep, 02 EDA, 03 baseline)
```

The notebooks are kept as the historical record of the analysis. They are not
part of the pipeline; `src/home_credit` is.

---

## Known constraints

- **`pandas` is pinned below 3.0** because `mlflow>=3` requires it. Re-resolve the
  whole dependency set before lifting that cap.
- **The feature store covers the train+test population.** Scoring a genuinely new
  applicant requires running `build_features` over their history first; the API
  returns 404 for unknown ids rather than guessing.
- **Labels arrive months after the decision**, so post-deployment performance
  cannot be measured immediately. Drift detection on scoring batches is the
  early-warning signal; the prediction log is what makes the delayed evaluation
  possible once outcomes land.
