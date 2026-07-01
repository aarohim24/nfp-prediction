# NFP Peak Day Prediction

A Python pipeline for menstrual cycle ovulation (peak day) prediction using a real
published clinical dataset and a clinically grounded statistical method.

## Dataset

**Source**: Fehring, R. J. (2012). Menstrual Cycle Data. *Randomized Comparison of Two
Internet Supported Methods of Natural Family Planning*. Dataset 7.
https://epublications.marquette.edu/data_nfp/7

The dataset contains approximately 1,600 to 1,700 menstrual cycles from the Marquette
University Natural Family Planning (NFP) randomized trial. Each row is one cycle and
includes cycle length, estimated day of ovulation (peak day), luteal phase length, menses
scores, and subject demographics. Data reuse is consented per the original study protocol.
The CSV is downloaded automatically on first run from the public repository.

## Clinical Method Being Implemented

### What is the peak day?

The peak day is the last day of the most fertile quality cervical mucus in a cycle.
It corresponds closely to ovulation (the Estimated Day of Ovulation, or EDO, in the
dataset). Accurate peak day prediction is central to fertility awareness based methods
(FABM) of family planning and increasingly relevant to wearable based cycle tracking.

### Baseline: Standard Days Method (SDM) Calendar Rule

The Standard Days Method, developed and validated at Georgetown University and used by
Fehring et al. as a clinical comparator, applies a simple calendar rule:

    predicted peak day = cycle length - 14

The constant 14 represents the assumed population average luteal phase (the interval from
ovulation to the onset of the next menses). This is a forward anchored prediction: start
from the last menstrual period, add the expected follicular phase length.

The limitation of this approach is that the follicular phase (from menses onset to
ovulation) varies substantially: within a given population, follicular phase lengths range
from roughly 7 to 21 days, with a standard deviation of 3 to 7 days across cycles and
subjects. Pinning predictions to a fixed luteal constant does not capture individual
variation.

### Improved Model: Subject Level Bayesian Luteal Posterior

The physiological insight is this: the luteal phase is regulated by the lifespan of the
corpus luteum, which is a hormonally constrained process. Unlike the follicular phase
(which responds to nutrition, stress, illness, and ovarian reserve), luteal phase length
is relatively stable within an individual, with a within subject standard deviation of
only 1 to 2 days. This was established empirically by Fehring, Schneider, and Raviele
(2006), who measured both phases across multi cycle datasets and found the luteal phase
to be far less variable.

This means that predicting backward from expected next menses onset is more accurate than
predicting forward from last menses onset. If we can estimate a subject's personal luteal
phase length accurately, then:

    predicted peak day = cycle length - individual luteal phase estimate

The Bayesian model builds this individual estimate from prior cycles of the same subject:

1. **Prior**: Population luteal phase distribution, Normal(mu=14, sigma=2), derived from
   the Fehring et al. population data.
2. **Likelihood**: Each observed cycle provides one luteal length measurement, modeled as
   Normal(mu subject, sigma within=1.5).
3. **Posterior update** (conjugate normal normal):
   With n prior cycles, the posterior mean is a precision weighted average of the
   population prior and the observed subject mean. As n increases, the posterior
   converges toward the subject's true individual luteal mean.
4. **Prediction**: `predicted peak = cycle_length - posterior_luteal_mean`

For the very first cycle of a subject (no prior history), the model falls back to the
population prior. This is the correct Bayesian behavior and does not introduce leakage.

### Why This Should Outperform the Baseline

| Source of variability | Follicular phase | Luteal phase |
|---|---|---|
| Within subject SD (days) | 3 to 7 | 1 to 2 |
| Sensitive to external factors | Yes (stress, illness) | Relatively stable |
| Benefits from individual estimation | Marginally | Substantially |

By anchoring predictions to the luteal phase posterior rather than a fixed population
constant, the model reduces the dominant source of prediction error. Even two or three
prior cycles produce a posterior that meaningfully outperforms the fixed 14 day rule.

### Connection to Wearable Physiology

Menstrual cycle phase is associated with measurable shifts in autonomic physiology:
resting heart rate rises approximately 1 to 3 bpm in the luteal phase, heart rate
variability (HRV) decreases, and basal body temperature elevates approximately 0.2 degrees
Celsius after ovulation. Accurate cycle phase prediction therefore supports personalized
recovery and performance baselining for wearable health devices, allowing algorithms to
adjust HRV and resting heart rate norms according to predicted phase rather than treating
all days equivalently.

## Project Structure

```
nfp_prediction/
  data/                      Raw CSV (downloaded automatically)
  src/
    data_loader.py           Download, clean, and structure the dataset
    models.py                Standard Days Baseline + Bayesian Luteal Model
    validation.py            Train/test evaluation, Wilcoxon signed rank test
    plots.py                 Three publication quality figures
    api.py                   FastAPI REST backend
  tests/
    test_models.py           Unit tests for model logic (54 tests, 100% src/models coverage)
    test_api.py              API integration tests (valid, invalid, edge cases)
  app.py                     Dash web dashboard with live API prediction demo
  run_pipeline.py            Orchestrator: run the full pipeline
  Dockerfile                 Container image for the FastAPI service
  Procfile                   Render.com web service start command (Dash)
  render.yaml                Render one click deploy configuration
  requirements.txt           Python dependencies
  README.md                  This file
  RESULTS.md                 Validation numbers and test coverage from the latest run
  plots/                     Saved PNG figures
```

## Validation Design

The train / test split is performed at the **subject level**, not the cycle level. This
prevents leakage: no subject appears in both the training and test partitions. The split is
80 / 20 by number of subjects, seeded for reproducibility (seed=42). Only subjects with at
least two clean cycles are included.

For the Bayesian model, predictions for test cycle k of a subject use only cycles 1
through k-1 of that subject. There is no dependence on training subjects at inference time.

Statistical comparison uses the **Wilcoxon signed rank test** on paired absolute errors
(one pair per test cycle), with effect size r = Z / sqrt(N) per Rosenthal (1991). This
nonparametric test makes no normality assumption on the error distribution.

## Setup and Usage

```bash
# 1. Create a virtual environment (optional but recommended)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python run_pipeline.py
```

The first run downloads the CSV (~290 KB) automatically. Subsequent runs use the cached
file. Plots are saved to `plots/` and results to `RESULTS.md`.

## API

The FastAPI backend exposes two routes and auto-generated OpenAPI documentation.

### Start the API locally

```bash
uvicorn src.api:app --reload --port 8000
# OpenAPI docs at http://localhost:8000/docs
```

### POST /predict

Accepts a subject cycle history and returns a personalised peak day estimate.

**Request body**

```json
{
  "current_cycle_length": 28,
  "past_luteal_lengths": [12.0, 13.0, 12.5]
}
```

**Validation rules**

| Field | Constraint | Error |
|---|---|---|
| current_cycle_length | integer in [21, 35] | 422 |
| past_luteal_lengths | list, minimum 1 item, each value in [5.0, 25.0] | 422 |

**Response** (200 OK)

```json
{
  "predicted_peak_day": 15.3,
  "confidence_interval_95": {"lower": 12.9, "upper": 17.6},
  "bayesian_estimate": 15.3,
  "baseline_estimate": 14.0,
  "posterior_luteal_mean": 12.7,
  "posterior_luteal_sigma": 1.2,
  "cycles_of_history": 3,
  "note": "Prediction based on 3 prior cycles. Posterior is partially personalised."
}
```

The 95% credible interval reflects uncertainty in the posterior luteal phase estimate.
It narrows as more cycles of history are provided.

### GET /model-info

Returns the locked validation metrics from the held-out test set as JSON.
No request body required.

```bash
curl http://localhost:8000/model-info
```

### GET /health

Health check endpoint. Returns `{"status": "ok"}` when the service is running.

### Docker

```bash
docker build -t cycle-insight-api .
docker run -p 8000:8000 cycle-insight-api
```

The `NFP_API_URL` environment variable tells the Dash frontend where the API is running.
Default is `http://localhost:8000`.

## Running Tests

```bash
python3 -m pytest tests/ -v --cov=src --cov-report=term-missing
```

54 tests across two files. `src/models.py` and `src/api.py` both achieve 100% coverage.


Fehring, R. J. (2012). Menstrual Cycle Data. *Randomized Comparison of Two
Internet Supported Methods of Natural Family Planning*. Dataset 7.
https://epublications.marquette.edu/data_nfp/7

Fehring, R. J., Schneider, M., and Raviele, K. (2006). Variability in the phases of the
menstrual cycle. *Journal of Obstetric, Gynecologic and Neonatal Nursing*, 35(3), 376 to 384.

Wilcox, A. J., Dunson, D., and Baird, D. D. (2000). The timing of the fertile window in
the menstrual cycle: day specific estimates from a prospective study. *BMJ*, 321(7271),
1259 to 1262.

Rosenthal, R. (1991). *Meta analytic procedures for social research* (revised edition).
Sage Publications.
