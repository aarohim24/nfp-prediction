"""
test_api.py
===========
Integration tests for src/api.py using FastAPI's TestClient (backed by
the starlette ASGI test runner, no live server required).

Each test class covers one endpoint. The valid input / invalid input /
edge case structure maps directly to the three categories requested in
the specification.
"""

import pytest
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


# ---- GET /health -------------------------------------------------------

class TestHealth:

    def test_returns_200(self):
        r = client.get("/health")
        assert r.status_code == 200

    def test_status_key(self):
        r = client.get("/health")
        assert r.json()["status"] == "ok"


# ---- GET /model-info ---------------------------------------------------

class TestModelInfo:

    def setup_method(self):
        self.r = client.get("/model-info")

    def test_returns_200(self):
        assert self.r.status_code == 200

    def test_has_bayesian_metrics(self):
        data = self.r.json()
        assert "bayesian_luteal_model" in data
        assert data["bayesian_luteal_model"]["mae_days"] == pytest.approx(1.258, abs=0.001)

    def test_has_baseline_metrics(self):
        data = self.r.json()
        assert "standard_days_baseline" in data
        assert data["standard_days_baseline"]["mae_days"] == pytest.approx(1.754, abs=0.001)

    def test_has_wilcoxon(self):
        data = self.r.json()
        assert "statistical_comparison" in data
        stat = data["statistical_comparison"]
        assert stat["W_statistic"] == pytest.approx(6562.5)
        assert stat["effect_size_r_rosenthal"] == pytest.approx(0.409, abs=0.001)

    def test_has_dataset_info(self):
        data = self.r.json()
        assert data["dataset"]["n_test_cycles"] == 276
        assert data["dataset"]["n_test_subjects"] == 28


# ---- POST /predict (valid inputs) ------------------------------------

class TestPredictValid:

    def _post(self, payload: dict):
        return client.post("/predict", json=payload)

    def test_basic_request_returns_200(self):
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [12.0, 13.0, 12.5],
        })
        assert r.status_code == 200

    def test_response_schema(self):
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [12.0],
        })
        body = r.json()
        expected_keys = {
            "predicted_peak_day",
            "confidence_interval_95",
            "bayesian_estimate",
            "baseline_estimate",
            "posterior_luteal_mean",
            "posterior_luteal_sigma",
            "cycles_of_history",
            "note",
        }
        assert expected_keys.issubset(body.keys())

    def test_ci_keys_present(self):
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [12.0, 13.0],
        })
        ci = r.json()["confidence_interval_95"]
        assert "lower" in ci and "upper" in ci

    def test_predicted_peak_inside_ci(self):
        r = self._post({
            "current_cycle_length": 30,
            "past_luteal_lengths": [13.0, 12.0, 14.0],
        })
        body = r.json()
        assert body["confidence_interval_95"]["lower"] <= body["predicted_peak_day"]
        assert body["predicted_peak_day"] <= body["confidence_interval_95"]["upper"]

    def test_bayesian_and_predicted_peak_match(self):
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [12.0],
        })
        body = r.json()
        assert body["predicted_peak_day"] == pytest.approx(body["bayesian_estimate"])

    def test_baseline_is_cycle_minus_14(self):
        r = self._post({
            "current_cycle_length": 29,
            "past_luteal_lengths": [12.0],
        })
        body = r.json()
        assert body["baseline_estimate"] == pytest.approx(29 - 14.0)

    def test_cycles_of_history_reported(self):
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [12.0, 13.0, 11.5],
        })
        assert r.json()["cycles_of_history"] == 3

    def test_bayesian_differs_from_baseline_with_low_lp_history(self):
        """When past luteal lengths are well below 14, Bayesian > baseline."""
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [10.0, 10.0, 10.0, 10.0, 10.0],
        })
        body = r.json()
        assert body["bayesian_estimate"] > body["baseline_estimate"]

    def test_boundary_cycle_length_min(self):
        """Minimum valid cycle length (21) should be accepted."""
        r = self._post({
            "current_cycle_length": 21,
            "past_luteal_lengths": [12.0],
        })
        assert r.status_code == 200

    def test_boundary_cycle_length_max(self):
        """Maximum valid cycle length (35) should be accepted."""
        r = self._post({
            "current_cycle_length": 35,
            "past_luteal_lengths": [12.0],
        })
        assert r.status_code == 200

    def test_boundary_luteal_min(self):
        """Minimum valid luteal length (5.0) should be accepted."""
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [5.0],
        })
        assert r.status_code == 200

    def test_boundary_luteal_max(self):
        """Maximum valid luteal length (25.0) should be accepted."""
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [25.0],
        })
        assert r.status_code == 200


# ---- POST /predict (invalid inputs, expect 422) ----------------------

class TestPredictInvalid:

    def _post(self, payload: dict):
        return client.post("/predict", json=payload)

    def test_cycle_too_short_rejected(self):
        """Cycle length below 21 must be rejected with 422."""
        r = self._post({
            "current_cycle_length": 20,
            "past_luteal_lengths": [12.0],
        })
        assert r.status_code == 422

    def test_cycle_too_long_rejected(self):
        """Cycle length above 35 must be rejected with 422."""
        r = self._post({
            "current_cycle_length": 36,
            "past_luteal_lengths": [12.0],
        })
        assert r.status_code == 422

    def test_empty_luteal_history_rejected(self):
        """Empty past_luteal_lengths list must be rejected with 422."""
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [],
        })
        assert r.status_code == 422

    def test_luteal_too_low_rejected(self):
        """Luteal length below 5 must be rejected with 422."""
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [4.9],
        })
        assert r.status_code == 422

    def test_luteal_too_high_rejected(self):
        """Luteal length above 25 must be rejected with 422."""
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [25.1],
        })
        assert r.status_code == 422

    def test_missing_cycle_length_rejected(self):
        """Absent required field must be rejected with 422."""
        r = self._post({"past_luteal_lengths": [12.0]})
        assert r.status_code == 422

    def test_missing_luteal_lengths_rejected(self):
        """Absent required field must be rejected with 422."""
        r = self._post({"current_cycle_length": 28})
        assert r.status_code == 422

    def test_one_invalid_in_list_rejected(self):
        """A single out-of-range value in the list must reject the whole request."""
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [12.0, 13.0, 30.0],  # 30 is out of range
        })
        assert r.status_code == 422

    def test_non_numeric_cycle_rejected(self):
        """Non-numeric cycle length must be rejected."""
        r = self._post({
            "current_cycle_length": "twenty-eight",
            "past_luteal_lengths": [12.0],
        })
        assert r.status_code == 422


# ---- Edge cases -------------------------------------------------------

class TestPredictEdgeCases:

    def _post(self, payload: dict):
        return client.post("/predict", json=payload)

    def test_single_cycle_of_history(self):
        """A single luteal observation is the minimum valid input."""
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [12.0],
        })
        assert r.status_code == 200
        body = r.json()
        assert body["cycles_of_history"] == 1
        assert "1 prior cycle" in body["note"]

    def test_large_history_produces_narrow_ci(self):
        """Many prior observations should produce a narrower CI than one."""
        r_one = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [12.0],
        })
        r_many = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [12.0] * 20,
        })
        ci_one  = r_one.json()["confidence_interval_95"]
        ci_many = r_many.json()["confidence_interval_95"]
        width_one  = ci_one["upper"]  - ci_one["lower"]
        width_many = ci_many["upper"] - ci_many["lower"]
        assert width_many < width_one

    def test_luteal_history_at_population_mean_returns_baseline(self):
        """When history is exactly at mu_0=14, Bayesian converges to baseline."""
        r = self._post({
            "current_cycle_length": 28,
            "past_luteal_lengths": [14.0] * 30,
        })
        body = r.json()
        assert body["bayesian_estimate"] == pytest.approx(body["baseline_estimate"], abs=0.05)


# ---- OpenAPI docs accessible ------------------------------------------

class TestDocs:

    def test_openapi_json_accessible(self):
        r = client.get("/openapi.json")
        assert r.status_code == 200

    def test_docs_ui_accessible(self):
        r = client.get("/docs")
        assert r.status_code == 200
