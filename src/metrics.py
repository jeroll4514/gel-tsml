"""
Held-out scoring with uncertainty: ROC curves, ROC AUC, and 95% confidence intervals.

Windows from one experiment overlap and are strongly autocorrelated, so they are not
independent samples.  Every confidence interval here resamples whole experiments
(a cluster bootstrap), never individual windows.

Prediction DataFrames are the ones from cross_validation.test_predictions:
    columns experiment, t, true_k, pred_k
"""

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, roc_curve

def binary_auc(df: pd.DataFrame, y_col: str = "true_1", p_col: str = "pred_1") -> float:
	""" Pooled ROC AUC of score p_col for the 0/1 label y_col.  NaN when only one class is present """
	y = df[y_col].to_numpy()
	if y.min() == y.max():
		return np.nan
	return roc_auc_score(y, df[p_col].to_numpy())

def multiclass_auc(df: pd.DataFrame, num_classes: int) -> float:
	"""
	Macro one-vs-rest ROC AUC: the mean of each class' binary AUC (true_k vs. pred_k).
	NaN unless every class is present, so every class counts equally.
	"""
	aucs = [binary_auc(df, f"true_{k}", f"pred_{k}") for k in range(num_classes)]
	return np.nan if np.isnan(aucs).any() else float(np.mean(aucs))

def _resample(groups: list, rng: np.random.Generator) -> pd.DataFrame:
	""" Draw len(groups) whole groups with replacement """
	return pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))], ignore_index=True)

def cluster_bootstrap(
	df: pd.DataFrame,
	statistic,
	group: str = "experiment",
	n_boot: int = 2000,
	seed: int = 0,
	level: float = 0.95
) -> dict:
	"""
	Point estimate and percentile confidence interval of statistic(df), resampling whole groups with replacement

	Args:
		statistic: function(DataFrame) -> float, NaN when undefined (e.g. a resample drew only one class)
		group: column that defines the independent units (experiments)
		n_boot: number of bootstrap resamples
		seed: random seed, fixed so the intervals are reproducible
		level: confidence level of the interval

	Returns dict with:
		estimate: statistic on the full data
		ci_low/ci_high: percentile interval over the valid resamples
		n_valid: resamples where the statistic was defined (NaN resamples are dropped)
	"""

	rng = np.random.default_rng(seed)
	groups = [g for _, g in df.groupby(group)]

	draws = np.array([statistic(_resample(groups, rng)) for _ in range(n_boot)], dtype=float)
	draws = draws[~np.isnan(draws)]

	alpha = 100 * (1 - level) / 2
	ci_low, ci_high = np.percentile(draws, [alpha, 100 - alpha]) if draws.size else (np.nan, np.nan)

	return {"estimate": statistic(df), "ci_low": ci_low, "ci_high": ci_high, "n_valid": draws.size}

def _tpr_on_grid(y: np.ndarray, p: np.ndarray, fpr_grid: np.ndarray) -> np.ndarray:
	"""
	ROC curve evaluated at each false-positive rate in fpr_grid, joining the ROC points with straight lines like
	roc_auc_score does.  Tied scores give diagonal segments, which a step function would underestimate. Repeated
	FPR values (vertical segments) use the top of the segment.
	"""

	fpr, tpr, _ = roc_curve(y, p)
	j = np.clip(np.searchsorted(fpr, fpr_grid, side="right") - 1, 0, len(fpr) - 2)
	span = fpr[j + 1] - fpr[j]
	frac = np.where(span > 0, (fpr_grid - fpr[j]) / np.where(span > 0, span, 1.0), 1.0)

	return tpr[j] + np.clip(frac, 0, 1) * (tpr[j + 1] - tpr[j])

def roc_with_band(
	df: pd.DataFrame,
	y_col: str = "true_1",
	p_col: str = "pred_1",
	group: str = "experiment",
	n_boot: int = 2000,
	seed: int = 0,
	level: float = 0.95,
	num_points: int = 101
) -> dict:
	"""
	Pooled ROC curve plus a pointwise bootstrap band (whole groups resampled) of the TPR on a fixed FPR grid.

	Returns dict with:
		fpr, tpr: the pooled ROC curve (sklearn roc_curve)
		fpr_grid, tpr_low, tpr_high: the band, for plt.fill_between
	"""

	rng = np.random.default_rng(seed)
	groups = [g for _, g in df.groupby(group)]
	fpr_grid = np.linspace(0, 1, num_points)

	curves = []
	for _ in range(n_boot):
		sample = _resample(groups, rng)
		y = sample[y_col].to_numpy()
		if y.min() != y.max():
			curves.append(_tpr_on_grid(y, sample[p_col].to_numpy(), fpr_grid))

	alpha = 100 * (1 - level) / 2
	tpr_low, tpr_high = np.percentile(np.asarray(curves), [alpha, 100 - alpha], axis=0)
	fpr, tpr, _ = roc_curve(df[y_col].to_numpy(), df[p_col].to_numpy())

	return {"fpr": fpr, "tpr": tpr, "fpr_grid": fpr_grid, "tpr_low": tpr_low, "tpr_high": tpr_high}
