"""
api.py
======
FastAPI REST backend for the NFP Peak Day Prediction project.

Endpoints
---------
POST /predict
    Accept a subject cycle history and return a Bayesian peak day estimate,
    a 95% credible interval, and the Standard Days baseline for comparison.

GET /model-info
    Return the validated performance metrics from the held-out test set
    (MAE, RMSE, Wilcoxon W and p value, effect size r).

GET /docs
    Auto-generated interactive OpenAPI documentation (Swagger UI).

Running locally
---------------
    uvicorn src.api:app --reload --port 8000

Running in production (Docker / Render)
----------------------------------------
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers 2
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

from src.models import BayesianLutealModel

# ---- Physiological bounds used for request validation -----------------
CYCLE_MIN = 21
CYCLE_MAX = 35
LUTEAL_MIN = 5.0
LUTEAL_MAX = 25.0

# ---- Frozen validation metrics (from held-out test set, seed=42) ------
# These numbers are final; the model, split, and methodology are locked.
# Source: run_pipeline.py evaluated on 276 test cycles across 28 subjects.
_MODEL_INFO: dict = {
    "dataset": {
        "source": "Fehring, R. J. (2012). Menstrual Cycle Data. Marquette University. Dataset 7.",
        "url": "https://epublications.marquette.edu/data_nfp/7",
        "n_train_cycles": 1209,
        "n_train_subjects": 115,
        "n_test_cycles": 276,
        "n_test_subjects": 28,
        "split_seed": 42,
    },
    "standard_days_baseline": {
        "mae_days": 1.754,
        "rmse_days": 2.271,
        "median_absolute_error_days": 1.5,
        "description": "Predicts peak day as cycle_length minus 14 (fixed population luteal constant).",
    },
    "bayesian_luteal_model": {
        "mae_days": 1.258,
        "rmse_days": 1.785,
        "median_absolute_error_days": 1.0,
        "improvement_over_baseline_pct": 28.3,
        "description": (
            "Builds a conjugate normal posterior over each subject's luteal phase "
            "length from prior cycle observations. Prediction is cycle_length minus "
            "the posterior mean. The posterior narrows as more cycles accumulate."
        ),
    },
    "statistical_comparison": {
        "test": "Wilcoxon signed rank on 276 paired absolute errors",
        "W_statistic": 6562.5,
        "p_value_two_tailed": 5.6e-14,
        "p_value_one_tailed": 2.8e-14,
        "effect_size_r_rosenthal": 0.409,
        "n_pairs": 276,
        "conclusion": "Statistically significant at alpha 0.05 (two tailed).",
    },
}

# ---- Singleton model instance -----------------------------------------
_bayes_model = BayesianLutealModel()


# ---- Pydantic request / response models --------------------------------

class PredictRequest(BaseModel):
    """
    Input for the /predict endpoint.

    All cycle lengths are validated against physiologically plausible ranges.
    At least one past luteal length is required to distinguish a personalised
    prediction from the population prior baseline.
    """

    current_cycle_length: Annotated[
        int,
        Field(
            ...,
            ge=CYCLE_MIN,
            le=CYCLE_MAX,
            description=f"Length of the current cycle in days. Must be in [{CYCLE_MIN}, {CYCLE_MAX}].",
            examples=[28],
        ),
    ]

    past_luteal_lengths: Annotated[
        list[float],
        Field(
            ...,
            min_length=1,
            description=(
                f"Luteal phase lengths (days) from previous cycles of this subject. "
                f"Each value must be in [{LUTEAL_MIN}, {LUTEAL_MAX}]. "
                "Minimum one observation required."
            ),
            examples=[[12.0, 13.0, 12.5]],
        ),
    ]

    @field_validator("past_luteal_lengths")
    @classmethod
    def validate_luteal_range(cls, values: list[float]) -> list[float]:
        """Reject any luteal length outside the physiologically plausible window."""
        for v in values:
            if not (LUTEAL_MIN <= v <= LUTEAL_MAX):
                raise ValueError(
                    f"Luteal length {v} is outside the plausible range "
                    f"[{LUTEAL_MIN}, {LUTEAL_MAX}] days."
                )
        return values


class ConfidenceInterval(BaseModel):
    """95% credible interval for the predicted peak day."""

    lower: float = Field(..., description="Lower bound of the 95% credible interval (days from cycle start).")
    upper: float = Field(..., description="Upper bound of the 95% credible interval (days from cycle start).")


class PredictResponse(BaseModel):
    """
    Prediction result from the /predict endpoint.

    The bayesian_estimate is the primary point prediction. The
    confidence_interval_95 reflects uncertainty in the subject's latent luteal
    phase length; it narrows as more cycles of history are provided.
    The baseline_estimate is included for direct comparison.
    """

    predicted_peak_day: float = Field(
        ...,
        description="Bayesian point estimate of the peak (ovulation) day from cycle start.",
    )
    confidence_interval_95: ConfidenceInterval = Field(
        ...,
        description="95% credible interval on the predicted peak day.",
    )
    bayesian_estimate: float = Field(
        ...,
        description="Bayesian Luteal Model point estimate (same as predicted_peak_day).",
    )
    baseline_estimate: float = Field(
        ...,
        description="Standard Days Baseline estimate (cycle_length minus 14).",
    )
    posterior_luteal_mean: float = Field(
        ...,
        description="Posterior mean of the subject luteal phase length used for prediction.",
    )
    posterior_luteal_sigma: float = Field(
        ...,
        description="Posterior standard deviation of the luteal phase estimate.",
    )
    cycles_of_history: int = Field(
        ...,
        description="Number of prior cycles used to build the posterior.",
    )
    note: str = Field(
        ...,
        description="Human readable description of the model state.",
    )


# ---- Application setup ------------------------------------------------

app = FastAPI(
    title="Cycle Insight API",
    description=(
        "REST API for menstrual cycle peak day (ovulation) prediction using a "
        "Bayesian luteal phase model trained on the Fehring et al. Marquette NFP "
        "dataset (2012). Validated on 276 held-out test cycles across 28 subjects."
    ),
    version="1.0.0",
    contact={
        "name": "Aarohi Mathur",
        "url": "https://github.com/aarohim24/nfp-prediction",
    },
    license_info={
        "name": "Data reuse consented per original Marquette NFP study protocol.",
    },
)

# Allow the Dash frontend to call this API from a different origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---- Routes -----------------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict peak (ovulation) day for a single cycle",
    tags=["Prediction"],
)
def predict(request: PredictRequest) -> PredictResponse:
    """
    Return a Bayesian peak day estimate for the given cycle length and subject history.

    The model computes a conjugate normal posterior over the subject luteal
    phase length using the provided past observations, then predicts:

        predicted_peak = current_cycle_length - posterior_luteal_mean

    The 95% credible interval reflects posterior uncertainty. With a single
    cycle of history the interval is approximately +/- 2.7 days; with five or
    more cycles it narrows to approximately +/- 1.3 days.

    Raises 422 if any input falls outside the physiologically plausible ranges
    (cycle length 21 to 35 days, each luteal length 5 to 25 days).
    """
    prediction = _bayes_model.predict_one(
        current_cycle_length=float(request.current_cycle_length),
        past_luteal_lengths=request.past_luteal_lengths,
    )

    n = prediction["n_history"]
    if n == 1:
        note = "Prediction based on 1 prior cycle. Posterior is still close to the population prior."
    elif n < 4:
        note = f"Prediction based on {n} prior cycles. Posterior is partially personalised."
    else:
        note = f"Prediction based on {n} prior cycles. Posterior is well personalised to this subject."

    return PredictResponse(
        predicted_peak_day=prediction["bayesian_estimate"],
        confidence_interval_95=ConfidenceInterval(
            lower=prediction["ci_lower_95"],
            upper=prediction["ci_upper_95"],
        ),
        bayesian_estimate=prediction["bayesian_estimate"],
        baseline_estimate=prediction["baseline_estimate"],
        posterior_luteal_mean=prediction["posterior_lp_mean"],
        posterior_luteal_sigma=prediction["posterior_lp_sigma"],
        cycles_of_history=n,
        note=note,
    )


@app.get(
    "/model-info",
    summary="Validation metrics for both models",
    tags=["Metadata"],
)
def model_info() -> dict:
    """
    Return the locked validation metrics computed on the held-out test set.

    These numbers are final and will not change between requests. The
    underlying dataset split (seed=42, 80/20 by subject) and methodology
    are frozen as described in RESULTS.md.
    """
    return _MODEL_INFO


@app.get("/health", summary="Health check", tags=["Metadata"])
def health() -> dict:
    """Return 200 OK when the service is up."""
    return {"status": "ok", "model": "BayesianLutealModel", "version": "1.0.0"}
