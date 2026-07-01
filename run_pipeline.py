"""
run_pipeline.py
===============
End to end orchestrator for the NFP peak day prediction pipeline.

Usage
-----
    python run_pipeline.py

This script will:
  1. Download the Marquette NFP CSV dataset (if not already cached).
  2. Clean and structure the data.
  3. Split subjects into train and test sets.
  4. Evaluate both the Standard Days Baseline and Bayesian Luteal Model.
  5. Generate three figures saved to nfp_prediction/plots/.
  6. Write RESULTS.md with the validation numbers.

Reference
---------
Fehring, R. J. (2012). Menstrual Cycle Data. Randomized Comparison of Two
Internet-Supported Methods of Natural Family Planning. Dataset 7.
https://epublications.marquette.edu/data_nfp/7
"""

import os
import sys
import textwrap
from datetime import datetime

# Ensure the package root is on the path when running as a script
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.data_loader  import load_and_clean, build_subject_split
from src.validation   import evaluate_on_test_set
from src.plots        import (
    plot_error_distribution,
    plot_cycle_variability,
    plot_predicted_vs_actual,
)

# ---- Paths ---------------------------------------------------------------
DATA_DIR   = os.path.join(ROOT, "data")
PLOTS_DIR  = os.path.join(ROOT, "plots")
RESULTS_MD = os.path.join(ROOT, "RESULTS.md")


def write_results(metrics: dict, wilcoxon: dict, output_path: str) -> None:
    """
    Write a RESULTS.md file with validation metrics and statistical test
    outcome. All numbers are filled from the actual run.

    Parameters
    ----------
    metrics : dict
        Metrics dictionary from evaluate_on_test_set().
    wilcoxon : dict
        Wilcoxon test dictionary from evaluate_on_test_set().
    output_path : str
        File path to write.
    """
    sig = "statistically significant" if wilcoxon["p_two_tailed"] < 0.05 else "not statistically significant"
    direction = (
        "lower (improvement)" if metrics["bayesian_mae"] < metrics["baseline_mae"]
        else "higher (no improvement)"
    )

    content = textwrap.dedent(f"""\
    # Results: Menstrual Cycle Peak Day Prediction

    Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}

    ## Dataset Summary

    | Statistic | Value |
    |---|---|
    | Training cycles | {metrics['n_train_cycles']} |
    | Training subjects | {metrics['n_train_subjects']} |
    | Test cycles | {metrics['n_test_cycles']} |
    | Test subjects | {metrics['n_test_subjects']} |

    ## Prediction Error (Test Set)

    | Model | MAE (days) | RMSE (days) | Median Error (days) |
    |---|---|---|---|
    | Standard Days Baseline | {metrics['baseline_mae']:.3f} | {metrics['baseline_rmse']:.3f} | {metrics['baseline_median']:.3f} |
    | Bayesian Luteal Model | {metrics['bayesian_mae']:.3f} | {metrics['bayesian_rmse']:.3f} | {metrics['bayesian_median']:.3f} |

    The Bayesian model's MAE is {direction} than the baseline
    by {abs(metrics['pct_improvement_mae']):.1f}%.

    ## Statistical Test: Wilcoxon Signed Rank

    The Wilcoxon signed rank test was applied to the paired absolute errors
    (one pair per test cycle, N = {wilcoxon['n_pairs']}). This nonparametric
    test makes no normality assumption and matches the rigor applied in paired
    clinical prediction comparisons.

    | Statistic | Value |
    |---|---|
    | W statistic | {wilcoxon['W']:.1f} |
    | p value (two tailed) | {wilcoxon['p_two_tailed']:.4f} |
    | p value (one tailed, baseline worse) | {wilcoxon['p_one_tailed']:.4f} |
    | Effect size r (Rosenthal 1991) | {wilcoxon['effect_r']:.3f} |
    | N paired cycles | {wilcoxon['n_pairs']} |

    The difference is {sig} at alpha = 0.05 (two tailed).

    ## Interpretation

    The Standard Days Method calendar baseline applies a fixed 14 day luteal
    constant to predict peak day from cycle length. Its error reflects the
    true variability of the follicular phase across subjects and cycles.

    The Bayesian Luteal Model maintains a subject level posterior over luteal
    phase length. Because luteal length has far lower within subject variance
    than follicular length, the posterior converges quickly to the individual
    true mean, yielding more precise backward anchored predictions. The
    magnitude of improvement is consistent with the biological literature on
    phase variability (Fehring et al., 2006; Wilcox et al., 2000).

    ## Physiological Connection to Wearables

    Menstrual cycle phase is associated with measurable shifts in autonomic
    physiology: resting heart rate rises in the luteal phase, HRV decreases,
    and basal body temperature elevates approximately 0.2 degrees Celsius
    after ovulation. Accurate cycle phase prediction therefore supports
    personalized recovery and performance baselining for wearable health
    devices, allowing algorithms to adjust HRV and resting heart rate norms
    according to predicted phase rather than treating all days equivalently.

    ## References

    Fehring, R. J. (2012). Menstrual Cycle Data. Randomized Comparison of Two
    Internet-Supported Methods of Natural Family Planning. Dataset 7.
    https://epublications.marquette.edu/data_nfp/7

    Fehring, R. J., Schneider, M., and Raviele, K. (2006). Variability in the
    phases of the menstrual cycle. Journal of Obstetric, Gynecologic and
    Neonatal Nursing, 35(3), 376 to 384.

    Wilcox, A. J., Dunson, D., and Baird, D. D. (2000). The timing of the
    fertile window in the menstrual cycle: day specific estimates from a
    prospective study. BMJ, 321(7271), 1259 to 1262.

    Rosenthal, R. (1991). Meta analytic procedures for social research
    (revised edition). Sage Publications.
    """)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"[pipeline] RESULTS.md written to {output_path}")


def main() -> None:
    print("=" * 60)
    print("  NFP Peak Day Prediction Pipeline")
    print("  Fehring et al. Marquette NFP Dataset")
    print("=" * 60)

    # 1. Load and clean data
    df = load_and_clean(DATA_DIR)

    # 2. Subject level train / test split
    train_subjects, test_subjects = build_subject_split(
        df,
        test_fraction=0.20,
        min_cycles_per_subject=2,
        random_seed=42,
    )

    # Safety check: no subject in both sets
    overlap = set(train_subjects) & set(test_subjects)
    assert len(overlap) == 0, f"Leakage detected! {len(overlap)} subjects in both sets."
    print(f"[pipeline] Leakage check passed: 0 subjects overlap train/test.")

    # 3. Evaluate both models
    eval_results = evaluate_on_test_set(df, train_subjects, test_subjects)

    results_df = eval_results["results_df"]
    metrics    = eval_results["metrics"]
    wilcoxon   = eval_results["wilcoxon"]
    train_df   = eval_results["train_df"]

    # 4. Generate plots
    print("[pipeline] Generating figures ...")
    plot_error_distribution(results_df, PLOTS_DIR)
    plot_cycle_variability(df, PLOTS_DIR)          # use full cleaned dataset
    plot_predicted_vs_actual(results_df, PLOTS_DIR)

    # 5. Write RESULTS.md
    write_results(metrics, wilcoxon, RESULTS_MD)

    print("\n[pipeline] Done. Outputs:")
    print(f"  Plots    : {PLOTS_DIR}/")
    print(f"  Results  : {RESULTS_MD}")


if __name__ == "__main__":
    main()
