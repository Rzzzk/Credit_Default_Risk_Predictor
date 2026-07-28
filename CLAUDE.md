# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Kaggle **Home Credit Default Risk** — predict probability of loan default (`TARGET`), scored by ROC AUC, built as a production MLOps system. The pipeline lives in `src/home_credit/`; the three notebooks are the historical exploration record and are **not** part of the pipeline. Read `README.md` first — it is the runbook.

## Environment

uv (`pyproject.toml` + `uv.lock`, Python 3.12). `make setup` installs everything plus pre-commit hooks.

```bash
make repro                 # full DVC pipeline
make test                  # pytest (43 tests, no data access needed)
make lint / make format    # ruff
make serve / make mlflow   # API on :8000, MLflow on :5000
make batch                 # score + submission + drift report
```

**`pandas` is pinned `<3` because `mlflow>=3` requires it.** The original project pinned `pandas>=3.0.2`, which makes the dependency set unsatisfiable. Do not lift the cap without re-resolving everything.

## Architecture

Five DVC stages, each a Hydra entrypoint under `src/home_credit/pipelines/`:

`build_features` → `validate` → `train` → `evaluate` / `batch_predict`

Plus `tune` (Optuna, outside the DAG — it writes `conf/model/<name>_tuned.yaml`).

Everything is config-driven from `conf/`. DVC's `params:` point at those same YAML files, so editing `conf/preprocess/default.yaml` invalidates `build_features` onward and nothing else.

### The load-bearing invariant

`CreditPreprocessor` (`src/home_credit/features/preprocessor.py`) is fitted **once** on train and stores every decision (kept columns, category orderings, sanitized name mapping, feature order). It is bundled *inside* the model artifact (`models/pyfunc.py` → `ModelBundle`), so training, batch scoring and the API all replay the identical transform.

This exists because the notebook pipeline derived `cat.codes` separately on train and test, so the same category string could get different integer codes in each — silent prediction corruption. **Never reintroduce per-frame category derivation.** `tests/test_preprocessor.py::test_category_codes_are_identical_across_frames` is the guard.

### Serving contract

Model input is the **raw merged feature frame** (application columns + aggregates), not a transformed one. Callers must pass frames through `normalize_input_frame()` first — MLflow enforces the signature *before* `predict` runs, so `category` dtype and integer-with-NaN columns fail otherwise. This bit us twice; both call sites (`batch_predict.score_in_chunks`, `FeatureStore.__init__`) already do it.

`load_local_bundle_model()` returns a `LocalCreditRiskModel` whose `predict(data)` matches `mlflow.pyfunc.PyFuncModel`, so the registry-unavailable fallback path is call-compatible with the registry path.

## Conventions

- Aggregated features carry a table prefix: `BURE_`, `PREV_`, `POS__`, `CRED_`, `INSP_`, plus `INST_` (installments domain features) and `BB_` (bureau_balance).
- Paths resolve through the `${project_root:}` OmegaConf resolver registered in `home_credit/__init__.py` — **not** `${hydra:runtime.cwd}`, which only works inside `@hydra.main` and breaks config composition from tests and the API.
- Tests and CI both build data via `home_credit.data.synthetic`; never add a test that needs `data/raw`.
- MLflow 3 uses registry **aliases** (`@champion`/`@challenger`), not deprecated stages.

## Baselines and gotchas

- Notebook baseline to beat: OOF AUC **0.78185**, Kaggle LB **0.77652** (commit `39313fe`). Current pipeline results are in `reports/metrics.json`.
- Raw scores go in the Kaggle submission (AUC is rank-based); calibrated probabilities go to the API. Don't swap them.
- Class weighting (`is_unbalance`/`scale_pos_weight`) is deliberately **off** — it destroys calibration. The imbalance is handled by the isotonic calibrator fitted on OOF predictions.
- The feature frames persisted by `build_features` are untransformed on purpose, so re-tuning preprocess thresholds never requires re-aggregating.
- Docker: MLflow records artifact paths absolutely, so a host-trained model won't load inside the containers. Either train via the `trainer` service or rely on the API's local-bundle fallback.
