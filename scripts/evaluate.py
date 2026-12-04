"""
Scores the held-out predictions that run_regression.py wrote to results/: ROC AUC
with 95% confidence intervals (resampling whole experiments) and ROC curves.  Only
reads results/*_predictions.csv, so nothing is refit.

    python -m scripts.evaluate

Writes to results/:
	auc.csv             task, model, class, AUC with its 95% CI, and the counts behind it
	roc_event_soon.png  pooled held-out ROC curve per model, with a bootstrap band
	roc_outcome.png     one-vs-rest ROC curve per outcome class, one panel per model
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg") # write files only, no display needed (WSL)
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import roc_curve

from src.metrics import binary_auc, multiclass_auc, cluster_bootstrap, roc_with_band
from src.windows import OUTCOMES

# ============================================================= #
# Settings

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
N_BOOT = 2000 # bootstrap resamples of whole experiments
SEED = 0      # fixed, so the intervals are reproducible
LEVEL = 0.95  # confidence level

pd.set_option("display.width", 200)

# ============================================================= #

def load_predictions(task_name: str) -> dict:
	""" model name --> held-out predictions DataFrame, for every results/<task>_<model>_predictions.csv """
	preds = {}
	for path in sorted(RESULTS_DIR.glob(f"{task_name}_*_predictions.csv")):
		model = path.name.removeprefix(f"{task_name}_").removesuffix("_predictions.csv")
		preds[model] = pd.read_csv(path)
	if not preds:
		raise FileNotFoundError(f"no {task_name}_*_predictions.csv in {RESULTS_DIR}, run scripts.run_regression first")

	return preds

def auc_row(task_name: str, model: str, label: str, df:pd.DataFrame, statistic, y_col: str) -> dict:
	""" One auc.csv row: AUC, its bootstrap CI, and how much data it rests on """
	ci = cluster_bootstrap(df, statistic, n_boot=N_BOOT, seed=SEED, level=LEVEL)
	return {
		"task": task_name,
		"model": model,
		"class": label,
		"auc": ci["estimate"],
		"ci_low": ci["ci_low"],
		"ci_high": ci["ci_high"],
		"n_experiments": df["experiment"].nunique(),
		"n_windows": len(df),
		"n_positive": int(df[y_col].sum()) if y_col else np.nan,
		"valid_resamples": ci["n_valid"]
	}

rows = []

event_preds = load_predictions("event_soon")
for model, df in event_preds.items():
	rows.append(auc_row("event_soon", model, "onset soon", df, binary_auc, "true_1"))

outcome_preds = load_predictions("outcome")
for model, df in outcome_preds.items():
	rows.append(auc_row("outcome", model, "macro", df, lambda d: multiclass_auc(d, len(OUTCOMES)), None))
	for k, c in enumerate(OUTCOMES):
		statistic = lambda d, k=k: binary_auc(d, f"true_{k}", f"pred_{k}")
		rows.append(auc_row("outcome", model, c, df, statistic, f"true_{k}"))

auc = pd.DataFrame(rows)
auc["n_positive"] = auc["n_positive"].astype("Int64") # whole numbers, blank for the macro rows
print(f"Pooled held-out ROC AUC with {100 * LEVEL:.0f}% CIs ({N_BOOT} resamples of whole experiments)")
print(auc.round(3).to_string(index=False))
auc.to_csv(RESULTS_DIR / "auc.csv", index=False)

# ============================================================= #
# Makes plots

def auc_label(task_name: str, model: str, label:str) -> str:
	r = auc[(auc["task"] == task_name) & (auc["model"] == model) & (auc["class"] == label)].iloc[0]
	return f"AUC {r['auc']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]"

def format_roc_axis(ax):
	ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1, label="chance")
	ax.set_xlim(0, 1)
	ax.set_ylim(0, 1.01)
	ax.set_aspect("equal")
	ax.set_xlabel("false positive rate")
	ax.set_ylabel("true positive rate")

# event_soon: one curve per model with its bootstrap band
fig, ax = plt.subplots(figsize=(4.5, 4.5), constrained_layout=True)
for model, df in event_preds.items():
	roc = roc_with_band(df, "true_1", "pred_1", n_boot=N_BOOT, seed=SEED, level=LEVEL)
	line, = ax.plot(roc["fpr"], roc["tpr"], lw=2, label=f"{model}: {auc_label('event_soon', model, 'onset soon')}")
	ax.fill_between(roc["fpr_grid"], roc["tpr_low"], roc["tpr_high"], color=line.get_color(), alpha=0.15, lw=0)
format_roc_axis(ax)
ax.set_title("event_soon, held-out (band = 95% CI over gels)", fontsize=9)
ax.legend(fontsize=7, loc="lower right")
fig.savefig(RESULTS_DIR / "roc_event_soon.png", dpi=150)

# outcome: one-vs-rest curve per class, one panel per model (no bands, they would overlap)
fig, axs = plt.subplots(nrows=1, ncols=len(outcome_preds), figsize=(4.5 * len(outcome_preds), 4.5), constrained_layout=True, squeeze=False)
for ax, (model, df) in zip(axs[0], outcome_preds.items()):
	for k, c in enumerate(OUTCOMES):
		fpr, tpr, _ = roc_curve(df[f"true_{k}"], df[f"pred_{k}"])
		ax.plot(fpr, tpr, lw=2, label=f"{c} vs rest: {auc_label('outcome', model, c)}")
	format_roc_axis(ax)
	ax.set_title(f"outcome, {model} (macro {auc_label('outcome', model, 'macro')})", fontsize=9)
	ax.legend(fontsize=7, loc="lower right")
fig.savefig(RESULTS_DIR / "roc_outcome.png", dpi=150)

print(f"\nWrote auc.csv, roc_event_soon.png, roc_outcome.png to {RESULTS_DIR.resolve()}")
