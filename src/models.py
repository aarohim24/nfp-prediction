"""
models.py
=========
Implements two peak day (ovulation) prediction models:

  1. StandardDaysBaseline
     The calendar method based on the Standard Days Method (SDM) as described
     by Fehring et al. Predicts peak day as cycle_length minus a fixed
     population luteal phase length of 14 days. This represents the simplest
     defensible clinical heuristic: assume ovulation occurs 14 days before
     the next expected menses.

  2. BayesianLutealModel
     A subject level Bayesian model that estimates the individual luteal phase
     posterior from prior cycle observations, then predicts:

         predicted_peak = cycle_length - posterior_luteal_estimate

     Physiological justification: the luteal phase is regulated by the corpus
     luteum lifespan and is far more stable (SD ~ 1 to 2 days within subjects)
     than the follicular phase (SD ~ 3 to 7 days). Anchoring backward from
     expected menses onset is therefore more precise than anchoring forward
     from the last menstrual period. Even two or three prior cycles are enough
     for the subject level posterior to substantially improve on the population
     prior.

     Implementation details:
       Prior: LP ~ Normal(mu_0=14.0, sigma_0=2.0)  [population hyperparameter]
       Likelihood: LP_i ~ Normal(mu_subj, sigma_known=1.5) [within-subject model]
       Posterior (conjugate normal normal):
         mu_n  = (mu_0 / sigma_0^2 + n * x_bar / sigma^2) / (1/sigma_0^2 + n/sigma^2)
         sigma_n^2 = 1 / (1/sigma_0^2 + n/sigma^2)

       For cycle k of a subject, only cycles 1 ... k-1 are used (no leakage).
       On cycle 1 (no prior data) the model falls back to the population prior.

Reference
---------
Fehring, R. J. (2012). Menstrual Cycle Data. Randomized Comparison of Two
Internet-Supported Methods of Natural Family Planning. Dataset 7.
https://epublications.marquette.edu/data_nfp/7
"""

import numpy as np
import pandas as pd


# Population hyperparameters (derived from Fehring et al. literature values)
POPULATION_LUTEAL_MEAN  = 14.0   # days
POPULATION_LUTEAL_SD    = 2.0    # prior standard deviation
WITHIN_SUBJECT_LUTEAL_SD = 1.5   # assumed measurement / within person noise


class StandardDaysBaseline:
    """
    Calendar baseline: predict peak day as cycle_length minus a fixed
    population luteal constant.

    Parameters
    ----------
    pop_luteal_length : float
        The assumed fixed luteal phase length in days. Default is 14, the
        standard clinical assumption used by the Standard Days Method.
    """

    def __init__(self, pop_luteal_length: float = POPULATION_LUTEAL_MEAN):
        self.pop_luteal_length = pop_luteal_length
        self.name = "Standard Days Baseline"

    def predict(self, cycle_lengths: pd.Series) -> pd.Series:
        """
        Predict peak day for a series of cycle lengths.

        Parameters
        ----------
        cycle_lengths : pd.Series
            Observed cycle lengths in days.

        Returns
        -------
        pd.Series
            Predicted peak day (day number from cycle start).
        """
        return cycle_lengths - self.pop_luteal_length


class BayesianLutealModel:
    """
    Subject level Bayesian model: estimate each subject's posterior luteal
    phase length from their own prior cycles, then predict peak day.

    The prior is a Normal distribution centered on the population mean
    luteal length. As more cycles accumulate for a subject, the posterior
    converges toward their individual mean. Prediction for cycle k uses
    only cycles 1 through k-1 (strictly no leakage).

    Parameters
    ----------
    mu_0 : float
        Population prior mean luteal phase length (days). Default 14.
    sigma_0 : float
        Population prior standard deviation (days). Default 2.
    sigma_within : float
        Assumed within subject luteal phase measurement noise (days).
        Default 1.5.
    """

    def __init__(
        self,
        mu_0: float = POPULATION_LUTEAL_MEAN,
        sigma_0: float = POPULATION_LUTEAL_SD,
        sigma_within: float = WITHIN_SUBJECT_LUTEAL_SD,
    ):
        self.mu_0         = mu_0
        self.sigma_0      = sigma_0
        self.sigma_within = sigma_within
        self.name         = "Bayesian Luteal Model"

    def _posterior_luteal_mean(
        self, prior_luteal_lengths: np.ndarray
    ) -> float:
        """
        Compute the posterior mean luteal phase given observed prior cycle
        luteal lengths for a single subject.

        Uses the conjugate normal normal update:
          mu_n = (mu_0 / sigma_0^2 + n * x_bar / sigma_w^2)
                 / (1 / sigma_0^2 + n / sigma_w^2)

        Parameters
        ----------
        prior_luteal_lengths : np.ndarray
            Array of observed luteal phase lengths from previous cycles.

        Returns
        -------
        float
            Posterior mean of the luteal phase length.
        """
        n = len(prior_luteal_lengths)

        if n == 0:
            # No prior data: return population prior mean
            return self.mu_0

        x_bar = np.mean(prior_luteal_lengths)

        precision_prior  = 1.0 / (self.sigma_0 ** 2)
        precision_data   = n   / (self.sigma_within ** 2)
        precision_total  = precision_prior + precision_data

        mu_posterior = (
            precision_prior * self.mu_0 + precision_data * x_bar
        ) / precision_total

        return float(mu_posterior)

    def predict_series(self, df: pd.DataFrame) -> pd.Series:
        """
        Predict peak days for a DataFrame that may contain multiple subjects
        and multiple cycles per subject. For each cycle, only preceding cycles
        of the same subject are used.

        The DataFrame must be sorted by (subject_id, cycle_num) before calling.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain columns: subject_id, cycle_num, cycle_length,
            luteal_length (the observed luteal length used only for building
            the posterior from PRIOR cycles).

        Returns
        -------
        pd.Series
            Predicted peak days, indexed identically to df.
        """
        predictions = pd.Series(index=df.index, dtype=float)

        for subject_id, group in df.groupby("subject_id", sort=False):
            group_sorted = group.sort_values("cycle_num")
            luteal_history = []

            for row_idx, row in group_sorted.iterrows():
                # Posterior based only on prior cycles
                posterior_lp = self._posterior_luteal_mean(
                    np.array(luteal_history)
                )
                pred = row["cycle_length"] - posterior_lp
                predictions.at[row_idx] = pred

                # Now add this cycle's observed luteal length to history
                if not pd.isna(row["luteal_length"]):
                    luteal_history.append(row["luteal_length"])

        return predictions
