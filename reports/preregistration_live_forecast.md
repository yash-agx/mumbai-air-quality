# Pre-registration — does the forecast hold up on real days?

Written and committed **before the first live forecast number was issued**. The
only entry in the log so far is 18 December 2026, marked unavailable because of
a network outage.

**Why.** The result in [`forecast.md`](forecast.md) is a back-test: the 72 h
delay was simulated on data downloaded later. OpenAQ does not show when a
reading arrived or was corrected, so it cannot prove the forecast works with
what is really available on the evening it is made. The live log can, because
each forecast is published before its day happens.

## What is scored

- **Forecasts:** rows in `forecast_log.csv` on the `forecast-data` branch with
  target days from **19 December 2026 to 31 March 2027**, made by the frozen
  version B model. Git history shows when each row was published.
- **In time:** only forecasts issued before 00:00 IST of their target day count.
  Later ones (the computer was off) are counted and reported, not scored.
- **Actual value:** the citywide daily mean under the same rules as the
  back-test: the same 39 monitors, cleaning, 18 of 24 hours, at least 10
  monitors. Downloaded once, on or after 7 April 2027.
- **Baseline:** persistence, the `latest` value logged with each forecast.

## Decision rule

The same as the back-test: MAE at least **5% lower** than persistence, **and**
a 95% interval for the difference entirely below 0. The interval is a circular
block bootstrap over calendar days (7-day blocks, 2,000 resamples, seed 0),
which corrects the block handling found in review after the back-test.

Fewer than **60** scored days means no verdict. The period is not extended to
reach 60 or to change a result.

## Also reported, never deciding

- Days with a forecast, unavailable days, late days and days with no run.
- Bias, and how often the 80% range held the actual value.
- MAE by month.

**Predicted outcome**, stated so it can be wrong: it passes, with a smaller
improvement than the back-test's 19.8%.

## Rules while it runs

- The model, inputs and range stay frozen. If a bug changes a forecast, the fix
  and its date are written here, and results are given with and without the
  affected days.
- No accuracy figure from the live log is quoted before the scoring date.
- The result goes in the README whichever way it comes out.
