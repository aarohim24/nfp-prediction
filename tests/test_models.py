"""
test_models.py
==============
Unit tests for src/models.py covering both StandardDaysBaseline and
BayesianLutealModel with known analytical input/output cases.

The expected values for the Bayesian posterior tests are derived directly
from the conjugate normal normal update formula so the tests serve as both
regression guards and documentation of the mathematical intent.
"""

import numpy as np
import pandas as pd
import pytest

from src.models import (
    BayesianLutealModel,
    StandardDaysBaseline,
    POPULATION_LUTEAL_MEAN,
    POPULATION_LUTEAL_SD,
    WITHIN_SUBJECT_LUTEAL_SD,
)


# ---- StandardDaysBaseline --------------------------------------------

class TestStandardDaysBaseline:

    def test_default_luteal_constant(self):
        """Default pop_luteal_length is the population mean (14 days)."""
        model = StandardDaysBaseline()
        assert model.pop_luteal_length == POPULATION_LUTEAL_MEAN

    def test_predict_single_cycle(self):
        """cycle_length=28 with default constant gives peak day 14."""
        model = StandardDaysBaseline()
        result = model.predict(pd.Series([28]))
        assert float(result.iloc[0]) == pytest.approx(14.0)

    def test_predict_series(self):
        """Prediction is cycle_length minus the constant for all rows."""
        model = StandardDaysBaseline()
        lengths = pd.Series([26, 28, 30, 32])
        preds = model.predict(lengths)
        expected = [12.0, 14.0, 16.0, 18.0]
        for got, exp in zip(preds.tolist(), expected):
            assert got == pytest.approx(exp)

    def test_custom_luteal_constant(self):
        """Custom pop_luteal_length is applied correctly."""
        model = StandardDaysBaseline(pop_luteal_length=12.0)
        result = model.predict(pd.Series([28]))
        assert float(result.iloc[0]) == pytest.approx(16.0)

    def test_model_name(self):
        assert "Baseline" in StandardDaysBaseline().name


# ---- BayesianLutealModel._posterior_params ---------------------------

class TestPosteriorParams:
    """Analytical tests of the conjugate normal normal update."""

    def setup_method(self):
        self.model = BayesianLutealModel(
            mu_0=14.0,
            sigma_0=2.0,
            sigma_within=1.5,
        )

    def test_no_history_returns_prior(self):
        """With no observations the posterior equals the prior exactly."""
        mu, sigma = self.model._posterior_params(np.array([]))
        assert mu == pytest.approx(14.0)
        assert sigma == pytest.approx(2.0)

    def test_one_observation_pulls_toward_data(self):
        """A single observation of 12 pulls the posterior below the prior mean."""
        mu, sigma = self.model._posterior_params(np.array([12.0]))
        # precision_prior = 1/4 = 0.25
        # precision_data  = 1/2.25 ~ 0.4444
        # precision_total ~ 0.6944
        # mu_post = (0.25*14 + 0.4444*12) / 0.6944 ~ 12.72
        assert 12.0 < mu < 14.0
        assert mu == pytest.approx(12.72, abs=0.01)
        # sigma_post = 1/sqrt(0.6944) ~ 1.20
        assert sigma == pytest.approx(1.20, abs=0.01)

    def test_many_observations_converge_to_data_mean(self):
        """With many observations the posterior mean converges toward x_bar."""
        obs = np.full(50, 11.0)
        mu, sigma = self.model._posterior_params(obs)
        assert mu == pytest.approx(11.0, abs=0.05)

    def test_ci_narrows_with_more_data(self):
        """Posterior sigma decreases (CI narrows) as more observations arrive."""
        _, sigma_1  = self.model._posterior_params(np.array([12.0]))
        _, sigma_5  = self.model._posterior_params(np.array([12.0] * 5))
        _, sigma_20 = self.model._posterior_params(np.array([12.0] * 20))
        assert sigma_1 > sigma_5 > sigma_20

    def test_posterior_mean_is_same_as_legacy_method(self):
        """_posterior_luteal_mean and _posterior_params must return identical mu."""
        obs = np.array([11.0, 13.0, 12.5, 12.0])
        legacy_mu = self.model._posterior_luteal_mean(obs)
        new_mu, _  = self.model._posterior_params(obs)
        assert legacy_mu == pytest.approx(new_mu)


# ---- BayesianLutealModel.predict_one ---------------------------------

class TestPredictOne:

    def setup_method(self):
        self.model = BayesianLutealModel()

    def test_no_history_ci_is_prior_width(self):
        """With no history the CI width equals 2 * 1.96 * sigma_0."""
        result = self.model.predict_one(28.0, [])
        width = result["ci_upper_95"] - result["ci_lower_95"]
        expected_width = 2 * 1.959964 * POPULATION_LUTEAL_SD
        assert width == pytest.approx(expected_width, abs=0.01)

    def test_bayesian_estimate_vs_baseline(self):
        """With obs all equal 12, bayesian estimate should be higher than baseline."""
        # posterior_lp < 14  =>  predicted_peak > cycle_length - 14
        result = self.model.predict_one(28.0, [12.0, 12.0, 12.0])
        assert result["bayesian_estimate"] > result["baseline_estimate"]

    def test_predicted_peak_inside_ci(self):
        """The point estimate must fall inside the 95% credible interval."""
        result = self.model.predict_one(30.0, [13.0, 12.0, 14.0])
        assert result["ci_lower_95"] <= result["bayesian_estimate"] <= result["ci_upper_95"]

    def test_single_history_cycle(self):
        """Single cycle of history is handled without error."""
        result = self.model.predict_one(28.0, [13.0])
        assert result["n_history"] == 1
        assert isinstance(result["bayesian_estimate"], float)

    def test_n_history_reported_correctly(self):
        hist = [12.0, 13.0, 11.5]
        result = self.model.predict_one(28.0, hist)
        assert result["n_history"] == 3

    def test_baseline_formula(self):
        """Baseline estimate is always cycle_length minus 14."""
        result = self.model.predict_one(29.0, [12.0])
        assert result["baseline_estimate"] == pytest.approx(29.0 - 14.0)

    def test_output_keys_present(self):
        keys = {
            "bayesian_estimate", "baseline_estimate",
            "ci_lower_95", "ci_upper_95",
            "posterior_lp_mean", "posterior_lp_sigma", "n_history",
        }
        result = self.model.predict_one(28.0, [12.0])
        assert keys.issubset(result.keys())


# ---- BayesianLutealModel.predict_series ------------------------------

class TestPredictSeries:

    def setup_method(self):
        self.model = BayesianLutealModel()

    def _make_df(self, subject_id: str, cycle_lengths: list, luteal_lengths: list) -> pd.DataFrame:
        n = len(cycle_lengths)
        return pd.DataFrame({
            "subject_id":   [subject_id] * n,
            "cycle_num":    list(range(1, n + 1)),
            "cycle_length": cycle_lengths,
            "luteal_length": luteal_lengths,
        })

    def test_first_cycle_uses_prior(self):
        """Cycle 1 has no history so it uses the population prior (mu_0=14)."""
        df = self._make_df("s1", [28, 29], [12.0, 13.0])
        preds = self.model.predict_series(df)
        # Cycle 1: predicted = 28 - 14 = 14
        assert float(preds.iloc[0]) == pytest.approx(14.0)

    def test_second_cycle_uses_first_cycle(self):
        """Cycle 2 uses only cycle 1 luteal length to build the posterior."""
        df = self._make_df("s1", [28, 29], [12.0, 13.0])
        preds = self.model.predict_series(df)
        # Cycle 2 uses [12.0] as history
        mu_expected, _ = self.model._posterior_params(np.array([12.0]))
        expected_pred2 = 29.0 - mu_expected
        assert float(preds.iloc[1]) == pytest.approx(expected_pred2, abs=1e-6)

    def test_multiple_subjects_independent(self):
        """Each subject's posterior is computed independently."""
        df1 = self._make_df("s1", [28, 29, 30], [12.0, 12.0, 12.0])
        df2 = self._make_df("s2", [28, 29, 30], [14.0, 14.0, 14.0])
        combined = pd.concat([df1, df2]).reset_index(drop=True)
        preds = self.model.predict_series(combined)
        # Cycle 1 of each subject uses population prior -> same pred for same cycle_length
        s1_preds = preds[combined["subject_id"] == "s1"].tolist()
        s2_preds = preds[combined["subject_id"] == "s2"].tolist()
        # By cycle 3 the two subjects should have clearly different predictions
        assert s1_preds[2] != pytest.approx(s2_preds[2], abs=0.5)

    def test_output_length_matches_input(self):
        df = self._make_df("s1", [28, 29, 30, 31], [12.0] * 4)
        preds = self.model.predict_series(df)
        assert len(preds) == 4
