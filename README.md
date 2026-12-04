# gel-tsml

gel-tsml (time-series machine learning) implements the following machine learning models for active gel contraction experiments:
- Predicting when a contraction will occur: linear regression including regularization (Lasso, Ridge, or ElasticNet).
- Predicting what type of contraction will occur: logistic regression.

## Quickstart

To create the conda environment, simply ensure that Miniconda is installed and call the `create_conda_env` executable:
```Bash
cd gel-tsml
./create_conda_env
conda activate gel-tsml
```

Place the data file in `data/` (e.g. `data/Maskeddatatoupload.npz`), then run each script as a module from the repository root:
```Bash
python -m scripts.run_regression   # fit the models with nested cross-validation, write results/
python -m scripts.evaluate         # ROC AUC with 95% CIs and ROC curves from those results
```
`scripts.evaluate` only reads the predictions that `scripts.run_regression` saved, so it can be rerun without refitting.

Always use `python -m scripts.<filename>` from the repository root: running `python scripts/<filename>.py` fails with `ModuleNotFoundError: No module named 'src'`.

### Required packages
- `python`
- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `pip`
- `jax[cuda12]` / `jax`

## Layout
```
gel-tsml/
├── src/          # library modules (imported, not run directly)
├── scripts/      # entry points: settings, run, save outputs
├── data/         # input data (not tracked by git)
└── results/      # CSVs and figures (not tracked by git)
```

### `src/`
- `gel_io.py`: converts raw .txt/.npz data into a dict for analysis.
- `time_series.py`: sets up time-series data.  Converts prior dict into `X_full[experiment, frame, feature]`.
- `spatial_features.py`: performs spatial reductions, if applicable, such as averaging, determining percentiles, and PCA.
- `windows.py`: collects data into a sliding time window, classifying contraction "events" and target values.
- `jax_linear.py`/`sklearn_linear.py`: equivalent regression models with `Ridge`, `Lasso`, or `ElasticNet` regressions for event predictions, and `LogisticRegression` for event classifications.
- `cross_validation.py`: performs the cross-validation splits for given experimental data, always holding out whole experiments.
- `metrics.py`: ROC AUC, ROC curves, and 95% confidence intervals from resampling whole experiments (cluster bootstrap).

### `scripts/`
- `run_regression.py`: declare settings for a given calculation, perform modeling, and generate data/plots.
- `evaluate.py`: scores the saved held-out predictions with ROC AUC (with 95% CIs) and plots ROC curves.

### `results/`
- From `run_regression`: `summary.csv`, and per task and model `<task>_<model>_nested.csv`, `_pairs.csv` and `_predictions.csv`, plus validation-curve, coefficient, event-trace and PCA figures.
- From `evaluate`: `auc.csv`, `roc_event_soon.png`, and `roc_outcome.png`.

Uses scikit-learn and JAX to determine a linear regression model (with regularizations) to predict active gel contractions.
