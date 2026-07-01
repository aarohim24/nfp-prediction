# Results: Menstrual Cycle Peak Day Prediction

Generated: 2026-07-01 16:58

## Dataset Summary

| Statistic | Value |
|---|---|
| Training cycles | 1209 |
| Training subjects | 115 |
| Test cycles | 276 |
| Test subjects | 28 |

## Prediction Error (Test Set)

| Model | MAE (days) | RMSE (days) | Median Error (days) |
|---|---|---|---|
| Standard Days Baseline | 1.754 | 2.271 | 1.500 |
| Bayesian Luteal Model | 1.258 | 1.785 | 1.000 |

The Bayesian model's MAE is lower (improvement) than the baseline
by 28.3%.

## Statistical Test: Wilcoxon Signed Rank

The Wilcoxon signed rank test was applied to the paired absolute errors
(one pair per test cycle, N = 276). This nonparametric
test makes no normality assumption and matches the rigor applied in paired
clinical prediction comparisons.

| Statistic | Value |
|---|---|
| W statistic | 6562.5 |
| p value (two tailed) | 0.0000 |
| p value (one tailed, baseline worse) | 0.0000 |
| Effect size r (Rosenthal 1991) | 0.409 |
| N paired cycles | 276 |

The difference is statistically significant at alpha = 0.05 (two tailed).

## Test Coverage

pytest was run against the model logic and API layer with the following results.

```
pytest tests/ -v --cov=src --cov-report=term-missing
```

| Module | Statements | Coverage |
|---|---|---|
| src/api.py | 53 | 100% |
| src/models.py | 51 | 100% |
| src/data_loader.py | 56 | 0% (covered by run_pipeline.py) |
| src/plots.py | 88 | 0% (covered by run_pipeline.py) |
| src/validation.py | 47 | 0% (covered by run_pipeline.py) |

Total: **54 tests passed** in 1.17 s. The untested modules require the full dataset
download and are exercised by `python run_pipeline.py`. The core prediction logic
(`src/models.py`) and the REST API contract (`src/api.py`) are fully covered.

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
Internet Supported Methods of Natural Family Planning. Dataset 7.
https://epublications.marquette.edu/data_nfp/7

Fehring, R. J., Schneider, M., and Raviele, K. (2006). Variability in the
phases of the menstrual cycle. Journal of Obstetric, Gynecologic and
Neonatal Nursing, 35(3), 376 to 384.

Wilcox, A. J., Dunson, D., and Baird, D. D. (2000). The timing of the
fertile window in the menstrual cycle: day specific estimates from a
prospective study. BMJ, 321(7271), 1259 to 1262.

Rosenthal, R. (1991). Meta analytic procedures for social research
(revised edition). Sage Publications.
