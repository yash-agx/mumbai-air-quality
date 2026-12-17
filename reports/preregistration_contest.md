# Pre-registration — two forecast models, one city

Written **before the second model was scored on any day it was not trained on**.

**Question.** The app's forecast comes from one model. If a second model is built
separately, which is closer to the truth, and is the average of the two better
than either?

Two models that make different mistakes can cancel some of them out. If they
make the same mistakes, the average gains nothing.

## The models

| | first model | second model |
|---|---|---|
| what it is | the frozen version B model in `scripts/17_forecast.py` | `second_model/` |
| built from | 2024 and March 2025 to 26 August 2026 | March 2025 to 26 August 2026 |
| newest PM2.5 it may use | 72 h before issue | the same |
| weather | 48 h ahead forecast | the same |

The second model was built by a different AI coding assistant from
`second_model/BRIEF.md` and a data pack that stops on 26 August 2026
(`scripts/22_second_model_pack.py`). It was told not to look at this repository
or at later data. The repository is public, so that cannot be proved. It did
not get 2024, so if it loses, less training data may be part of the reason.

The **average** is the plain mean of the two forecasts. No weights are fitted.

## Two stages

1. **Back-test, once.** Target days 1 September to 14 December 2026. The second
   model has never been scored on them. The first model's result there is
   already published, so this stage is new only for the second model and the
   average.
2. **Live.** Target days **20 December 2026 to 31 March 2027**, each forecast
   published before its day begins. Scored once, on or after 7 April 2027, with
   the timing rules of `preregistration_live_forecast.md`.

Stage 2 is the main result. Both models stay frozen from the back-test on. The
code checks the second model's fingerprint every time it runs.

## Scoring, the same in both stages

Days are scored when both models and persistence have a forecast and the actual
value exists. The metric is MAE. Intervals are 95%, from a circular bootstrap
over calendar days (7-day blocks, 2,000 resamples, seed 0). Fewer than 60
scored days means no verdict.

- **Second model is useful:** MAE at least 5% below persistence, and the
  interval for the difference entirely below 0.
- **Winner:** the model with the lower MAE, only if the interval for the
  difference between the two leaves out 0. Otherwise **no clear winner**.
- **Average helps:** its MAE is below that of the better model, and the interval
  for that difference is entirely below 0. Otherwise no clear gain.

Also reported, never deciding: bias, how often each 80% range held, how similar
the two models' errors are, and days only the second model could forecast.

**In the app, the winner leads.** After the back-test, and again after the live
result:

- if the average helps, the app leads with the average;
- otherwise a clear winner leads, the second model only if it is also useful;
- if it is too close to call, or there are too few days, nothing changes. The
  first model leads now.

The second model's number is shown beside the main one only if it is useful.
Which forecast leads does not change what is logged or scored. No live score is
quoted before the scoring date.

**Predicted outcome**, stated so it can be wrong: no clear winner in the
back-test, and the average has the lowest MAE but without a clear gain.

The result is reported whichever way it comes out.

## Changes

- **18 December 2026, after the back-test, display only.** The app shows one
  forecast, from whichever leads. The second model's number is no longer shown
  beside it, because several numbers for one day would confuse people using the
  map. Nothing about logging, scoring or who leads has changed.
