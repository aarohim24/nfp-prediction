"""
plots.py
========
Generates three publication quality figures for the NFP peak day prediction
pipeline.

  Plot 1: Error distribution comparison (violin + box plot overlay)
          Absolute prediction error for Baseline vs Bayesian model.

  Plot 2: Cycle length variability
          Histogram of cycle lengths across the full cleaned dataset,
          with follicular and luteal phase contributions marked.

  Plot 3: Predicted vs actual peak day
          Scatter plot for both models on the test set with the identity line.

All figures are saved as PNG files in the specified output directory.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non interactive backend; safe on all systems
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns

# ---- Design tokens -------------------------------------------------------
PALETTE = {
    "baseline": "#E07B54",   # warm amber
    "bayesian": "#4C9BE8",   # steel blue
    "cycle":    "#7EC8A4",   # sage green
    "follicular": "#B57BEA", # lavender
    "luteal":   "#F0C464",   # gold
}

FONT_FAMILY = "DejaVu Sans"
TITLE_SIZE  = 14
LABEL_SIZE  = 11
TICK_SIZE   = 9

plt.rcParams.update({
    "font.family":        FONT_FAMILY,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.titlesize":     TITLE_SIZE,
    "axes.labelsize":     LABEL_SIZE,
    "xtick.labelsize":    TICK_SIZE,
    "ytick.labelsize":    TICK_SIZE,
    "figure.dpi":         150,
    "savefig.dpi":        150,
    "savefig.bbox":       "tight",
})


def _save(fig: plt.Figure, output_dir: str, filename: str) -> str:
    """Save figure and return file path."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path)
    plt.close(fig)
    print(f"[plots] Saved: {path}")
    return path


# --------------------------------------------------------------------------
# Plot 1: Error distribution comparison
# --------------------------------------------------------------------------
def plot_error_distribution(
    results_df: pd.DataFrame,
    output_dir: str,
) -> str:
    """
    Side by side violin + box plots of absolute prediction error.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output from validation.evaluate_on_test_set(); must contain
        baseline_error and bayesian_error columns.
    output_dir : str
        Directory to save the figure.

    Returns
    -------
    str : Path to saved figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    # Build long form dataframe for seaborn
    plot_data = pd.concat([
        pd.DataFrame({
            "model": "Standard Days\nBaseline",
            "Absolute Error (days)": results_df["baseline_error"],
        }),
        pd.DataFrame({
            "model": "Bayesian\nLuteal Model",
            "Absolute Error (days)": results_df["bayesian_error"],
        }),
    ]).reset_index(drop=True)

    colors = [PALETTE["baseline"], PALETTE["bayesian"]]

    # Violin
    sns.violinplot(
        data=plot_data,
        x="model",
        y="Absolute Error (days)",
        hue="model",
        palette=colors,
        inner=None,
        alpha=0.55,
        ax=ax,
        linewidth=0,
        legend=False,
    )

    # Box plot overlay
    sns.boxplot(
        data=plot_data,
        x="model",
        y="Absolute Error (days)",
        hue="model",
        palette=colors,
        width=0.18,
        linewidth=1.4,
        fliersize=2.5,
        ax=ax,
        zorder=3,
        legend=False,
    )

    # Annotate medians
    for i, col in enumerate(["baseline_error", "bayesian_error"]):
        median_val = results_df[col].median()
        ax.text(
            i, median_val + 0.15,
            f"Median\n{median_val:.2f}d",
            ha="center", va="bottom", fontsize=8.5,
            color="white" if i == 1 else "black",
            fontweight="bold",
        )

    ax.set_title(
        "Absolute Peak Day Prediction Error\n"
        "Standard Days Baseline vs Bayesian Luteal Model",
        fontweight="bold", pad=12,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Absolute Error (days)")
    ax.yaxis.set_major_locator(mticker.MultipleLocator(1))
    ax.grid(axis="y", linewidth=0.5, alpha=0.4, linestyle="--")

    n = len(results_df)
    ax.text(
        0.98, 0.97,
        f"n = {n} test cycles",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=8.5, color="#666666",
    )

    return _save(fig, output_dir, "01_error_distribution.png")


# --------------------------------------------------------------------------
# Plot 2: Cycle length variability
# --------------------------------------------------------------------------
def plot_cycle_variability(
    df: pd.DataFrame,
    output_dir: str,
) -> str:
    """
    Histogram of cycle lengths for the full cleaned dataset, plus overlaid
    follicular and luteal phase distributions (stacked).

    Parameters
    ----------
    df : pd.DataFrame
        Full cleaned dataset from data_loader.load_and_clean().
    output_dir : str
        Directory to save the figure.

    Returns
    -------
    str : Path to saved figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Cycle length histogram
    ax = axes[0]
    ax.hist(
        df["cycle_length"].dropna(),
        bins=np.arange(14.5, 51.5, 1),
        color=PALETTE["cycle"],
        edgecolor="white",
        linewidth=0.4,
        alpha=0.85,
    )
    mean_cl = df["cycle_length"].mean()
    std_cl  = df["cycle_length"].std()
    ax.axvline(mean_cl, color="#333", linewidth=1.5, linestyle="--", label=f"Mean = {mean_cl:.1f}d")
    ax.set_title("Cycle Length Distribution", fontweight="bold", pad=10)
    ax.set_xlabel("Cycle Length (days)")
    ax.set_ylabel("Number of Cycles")
    ax.legend(fontsize=8.5)
    ax.text(
        0.97, 0.95,
        f"SD = {std_cl:.1f}d\nn = {len(df):,}",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=8.5, color="#444",
    )

    # Panel B: Follicular vs luteal phase distributions
    ax = axes[1]
    follicular = df["follicular_length"].dropna()
    luteal     = df["luteal_length"].dropna()

    bins = np.arange(2.5, 38.5, 1)
    ax.hist(
        follicular,
        bins=bins,
        color=PALETTE["follicular"],
        edgecolor="white",
        linewidth=0.4,
        alpha=0.70,
        label=f"Follicular  (SD={follicular.std():.1f}d)",
    )
    ax.hist(
        luteal,
        bins=bins,
        color=PALETTE["luteal"],
        edgecolor="white",
        linewidth=0.4,
        alpha=0.70,
        label=f"Luteal phase (SD={luteal.std():.1f}d)",
    )

    ax.set_title(
        "Follicular vs Luteal Phase Length Distribution\n"
        "(Luteal is far less variable: justifies backward anchoring)",
        fontweight="bold", pad=10,
    )
    ax.set_xlabel("Phase Length (days)")
    ax.set_ylabel("Number of Cycles")
    ax.legend(fontsize=8.5)

    fig.suptitle(
        "Menstrual Cycle Variability  |  Fehring et al. Marquette NFP Dataset",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()

    return _save(fig, output_dir, "02_cycle_variability.png")


# --------------------------------------------------------------------------
# Plot 3: Predicted vs actual peak day
# --------------------------------------------------------------------------
def plot_predicted_vs_actual(
    results_df: pd.DataFrame,
    output_dir: str,
) -> str:
    """
    Scatter plot of predicted vs actual peak day for both models on the test
    set, with a 45 degree identity line.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output from validation.evaluate_on_test_set().
    output_dir : str
        Directory to save the figure.

    Returns
    -------
    str : Path to saved figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    actual = results_df["peak_day"]
    all_vals = np.concatenate([actual, results_df["baseline_pred"], results_df["bayesian_pred"]])
    lo = np.floor(all_vals.min()) - 1
    hi = np.ceil(all_vals.max()) + 1

    for ax, pred_col, color, title, model_name in [
        (
            axes[0],
            "baseline_pred",
            PALETTE["baseline"],
            "Standard Days Baseline",
            "baseline",
        ),
        (
            axes[1],
            "bayesian_pred",
            PALETTE["bayesian"],
            "Bayesian Luteal Model",
            "bayesian",
        ),
    ]:
        pred = results_df[pred_col]
        mae  = results_df[f"{model_name}_error"].mean()

        ax.scatter(
            actual, pred,
            color=color,
            alpha=0.35,
            s=14,
            linewidths=0,
        )

        # Identity line (perfect prediction)
        ax.plot([lo, hi], [lo, hi], color="#333333", linewidth=1.2, linestyle="--", zorder=5, label="Perfect prediction")

        # Compute r^2 of regression line
        corr = np.corrcoef(actual, pred)[0, 1]
        r2   = corr ** 2

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("Actual Peak Day")
        ax.set_ylabel("Predicted Peak Day")

        ax.text(
            0.04, 0.95,
            f"MAE = {mae:.2f}d\nR\u00b2  = {r2:.3f}",
            transform=ax.transAxes,
            va="top", ha="left",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor=color,
                alpha=0.18,
                edgecolor=color,
            ),
        )

        ax.grid(linewidth=0.4, alpha=0.3, linestyle=":")

    fig.suptitle(
        "Predicted vs Actual Peak Day (Ovulation)  |  Test Set",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()

    return _save(fig, output_dir, "03_predicted_vs_actual.png")
