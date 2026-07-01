"""
validation.py
=============
Train / test evaluation for the NFP peak day prediction models.

Design principles
-----------------
  Train / test split is performed at the subject level (not cycle level).
  This prevents temporal leakage: if a subject appears in both train and test
  sets, any information about their cycle pattern encoded in train cycles would
  bias test predictions.

  For the Bayesian model, predictions for a test subject's cycle k depend only
  on cycles 1 through k-1 of that same subject, so there is no train set
  dependency at inference time. The train set is used only to derive
  population hyperparameters if we were to tune them; in this implementation
  the priors are fixed at literature values and the train set is referenced
  only for descriptive statistics.

  Error metric: absolute error = |predicted_peak - actual_peak|
  Primary summary statistics: MAE and RMSE.
  Statistical comparison: Wilcoxon signed rank test on paired absolute errors,
  with effect size r = Z / sqrt(N).

Reference
---------
Fehring, R. J. (2012). Menstrual Cycle Data. Dataset 7.
https://epublications.marquette.edu/data_nfp/7
"""

import numpy as np
import pandas as pd
from scipy import stats

from src.models import StandardDaysBaseline, BayesianLutealModel


def evaluate_on_test_set(
    df: pd.DataFrame,
    train_subjects: list,
    test_subjects: list,
) -> dict:
    """
    Run both models on the test subjects and compute prediction errors.

    For each test cycle the function computes:
      baseline_error  = |baseline_pred - actual_peak|
      bayesian_error  = |bayesian_pred - actual_peak|

    The Bayesian model only uses prior cycles within the same subject so
    there is no dependence on the training set at inference time.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned full dataset from data_loader.load_and_clean().
    train_subjects : list
        Subject IDs in the training partition (used for descriptive stats).
    test_subjects : list
        Subject IDs in the test partition.

    Returns
    -------
    dict with keys:
        results_df   : pd.DataFrame  per cycle predictions and errors
        metrics      : dict          MAE / RMSE for each model
        wilcoxon     : dict          test statistic, p value, effect size r
        train_df     : pd.DataFrame  training cycles (for plot reference)
    """
    # Partition data
    train_df = df[df["subject_id"].isin(train_subjects)].copy()
    test_df  = df[df["subject_id"].isin(test_subjects)].copy()

    # Sort by subject and cycle (required for Bayesian cumulative updates)
    test_df = test_df.sort_values(["subject_id", "cycle_num"]).reset_index(drop=True)

    # --- Baseline model -------------------------------------------------
    baseline = StandardDaysBaseline()
    baseline_preds = baseline.predict(test_df["cycle_length"])

    # --- Bayesian model -------------------------------------------------
    bayes = BayesianLutealModel()
    bayesian_preds = bayes.predict_series(test_df)

    # --- Assemble results -----------------------------------------------
    results = test_df[["subject_id", "cycle_num", "cycle_length",
                        "peak_day", "luteal_length"]].copy()
    results["baseline_pred"]  = baseline_preds.values
    results["bayesian_pred"]  = bayesian_preds.values
    results["baseline_error"] = (results["baseline_pred"] - results["peak_day"]).abs()
    results["bayesian_error"] = (results["bayesian_pred"] - results["peak_day"]).abs()

    # Drop rows where either prediction is NaN (should be none after cleaning)
    results = results.dropna(subset=["baseline_error", "bayesian_error"])

    # --- Summary metrics ------------------------------------------------
    def metrics(errors: pd.Series, name: str) -> dict:
        return {
            f"{name}_mae":  float(errors.mean()),
            f"{name}_rmse": float(np.sqrt((errors ** 2).mean())),
            f"{name}_median": float(errors.median()),
        }

    metric_dict = {}
    metric_dict.update(metrics(results["baseline_error"], "baseline"))
    metric_dict.update(metrics(results["bayesian_error"], "bayesian"))
    metric_dict["n_test_cycles"]    = int(len(results))
    metric_dict["n_test_subjects"]  = int(results["subject_id"].nunique())
    metric_dict["n_train_cycles"]   = int(len(train_df))
    metric_dict["n_train_subjects"] = int(train_df["subject_id"].nunique())

    # --- Wilcoxon signed rank test on paired absolute errors ------------
    # H0: median of (baseline_error - bayesian_error) = 0
    # H1: baseline errors are larger (one tailed)
    w_stat, p_two_tailed = stats.wilcoxon(
        results["baseline_error"],
        results["bayesian_error"],
        alternative="two-sided",
    )
    p_one_tailed = p_two_tailed / 2  # directional test: baseline worse

    # Effect size: r = Z / sqrt(N)  (Rosenthal 1991)
    n = len(results)
    # scipy does not expose Z directly; compute from p value for normal approx
    z_stat = stats.norm.ppf(1 - p_two_tailed / 2)
    effect_r = z_stat / np.sqrt(n)

    wilcoxon_dict = {
        "W":           float(w_stat),
        "p_two_tailed": float(p_two_tailed),
        "p_one_tailed": float(p_one_tailed),
        "z_approx":    float(z_stat),
        "effect_r":    float(effect_r),
        "n_pairs":     int(n),
    }

    # --- Percent improvement --------------------------------------------
    pct_improvement_mae = (
        (metric_dict["baseline_mae"] - metric_dict["bayesian_mae"])
        / metric_dict["baseline_mae"] * 100
    )
    metric_dict["pct_improvement_mae"] = float(pct_improvement_mae)

    print("\n[validation] ---- Results ----------------------------------------")
    print(f"  Test cycles        : {metric_dict['n_test_cycles']}")
    print(f"  Test subjects      : {metric_dict['n_test_subjects']}")
    print(f"  Baseline  MAE      : {metric_dict['baseline_mae']:.2f} days")
    print(f"  Bayesian  MAE      : {metric_dict['bayesian_mae']:.2f} days")
    print(f"  MAE improvement    : {pct_improvement_mae:.1f}%")
    print(f"  Wilcoxon W         : {w_stat:.1f}")
    print(f"  p (two tailed)     : {p_two_tailed:.4f}")
    print(f"  p (one tailed)     : {p_one_tailed:.4f}")
    print(f"  Effect size r      : {effect_r:.3f}")
    print("-------------------------------------------------------------------\n")

    return {
        "results_df": results,
        "metrics":    metric_dict,
        "wilcoxon":   wilcoxon_dict,
        "train_df":   train_df,
    }
