# Pre-registration — can tomorrow's citywide PM2.5 be forecast?

Written **before any forecast model was fitted** and committed on its own, so
the order can be checked. The only thing computed so far is how many days pass
the coverage rule below. That count uses data availability and no PM2.5 values.

**Question.** The main result is that differences between places are hard to
predict, while the citywide level carries most of the variation. So the level
is the thing worth forecasting. Does a small model using recent PM2.5 and the
weather forecast beat simply saying "tomorrow will be like the latest day"?

Seed 0. One model, one primary baseline, one test period, run once.

---

## Data

- **Training, main part:** `data/processed/pm25_clean.parquet` as shipped (39
  monitors, March 2025 to 27 August 2026). Target days up to and including
  **26 August 2026**.
- **Training, earlier part:** calendar year **2024** from the CPCB exports
  already used for the satellite comparison (21 monitors), read and cleaned by
  the same code as there. It is added because the shipped record holds only one
  full winter, and winter is when PM2.5 is highest. January and February 2025
  are missing from both, so no input window crosses that gap.
- **Test:** target days **1 September to 14 December 2026**. Nothing in this
  project has used these months. They are downloaded for the first time for
  this study, for the same 39 monitors, cleaned by the same `data/clean.py`,
  and stored in a separate file. The shipped file is not refreshed or changed,
  because every published result rests on it.
- **Weather:** Open-Meteo Previous Runs API, model `gfs_seamless`, 19.08 N
  72.88 E, CC BY 4.0. Only the `_previous_day2` series is used: the value that
  was forecast 48 hours before the hour it describes. Observed or reanalysis
  weather is **not** used, because it would hand the model weather that nobody
  knew at the time.

## Target and timing

- **Target:** citywide mean PM2.5 for one IST calendar day: the mean over
  monitors of each monitor's daily mean.
- **Coverage:** a monitor counts if it has at least 18 of the 24 hours, and a
  day counts if at least 10 monitors do. The same rule applies to every 24 h
  input window (and 4 of 6 hours for the 6 h window).
- **Issue time:** 19:00 IST on the day before the target. No PM2.5 reading
  after that is used. The last hour used is stamped 17:30 IST. `data/clean.py`
  rounds stamps down by up to 30 minutes, so that hour can run to 19:00, and an
  IST day's edges can be off by the same amount. Both sources are rounded the
  same way. A 48 h old weather forecast is always older than that.
- In the shipped record, 459 training days have every input for version A and
  446 for version B. 2024 adds up to about 360 more; `train` prints the count.

Two versions, because OpenAQ was measured at about 63 hours behind:

| version | newest PM2.5 allowed | what it answers |
|---|---|---|
| **A, fresh** | up to the issue time | is tomorrow predictable in principle? |
| **B, delayed** | up to 72 h before the issue time | could this run on the feed the project really has? |

## Model

Ridge regression on **log(target ÷ latest 24 h mean)**, so shrinking the
coefficients pulls the model towards the baseline and not away from it.

- **PM2.5 inputs:** log latest 24 h mean; log ratio of the last 6 h to that
  mean; log ratio of the 24 h before to that mean.
- **Season:** sine and cosine of day of year.
- **Forecast weather for the target day:** mean wind speed, mean eastward and
  northward wind, mean temperature, mean relative humidity, log(1 + total
  rain).

Inputs are standardised on training data. The ridge penalty is chosen from
10^-2 to 10^3 by MAE over 5 expanding-window folds inside training (each fold
predicts days later than everything it was fitted on). The model is then
fitted once on all training days, saved, and not changed.

**Baselines**

- **Persistence (primary):** target = latest available 24 h mean, with the same
  delay as the version it is compared to.
- **No-weather model (secondary):** the same ridge without the six weather
  inputs. It shows whether weather adds anything beyond recent PM2.5.

## Score and decision rule

- **Metric:** MAE in µg/m³ over test days where every method can be computed.
- **Interval:** paired difference in MAE, circular moving-block bootstrap with
  7-day blocks, 2,000 resamples, 95% percentile interval. Blocks, because
  neighbouring days are not independent.
- **A version passes if both hold:** MAE at least **5% lower** than
  persistence, and the interval for the difference entirely below 0.

| result | reading |
|---|---|
| A and B pass | forecastable, including on delayed data |
| only A passes | forecastable in principle, but not on this project's feed |
| only B passes | reported as mixed |
| neither passes | no useful skill over persistence; reported as a null |

**What goes on the map.** A "Tomorrow" panel is added only for a version that
passed, running on the same kind of input it was tested on. WAQI's single-hour
converted values are not the same quantity as a 24 h mean, so they are not a
substitute for version A's input.

**Thin data:** fewer than 60 scored test days means no verdict.

**Range:** an 80% range from the 10th and 90th percentiles of the training
folds' errors. It is shown in the app only if it covers 70–90% of test days.

**Predicted outcome**, stated so it can be wrong: A passes; B beats
persistence by a smaller percentage and may not pass.

## What this cannot answer

- Training holds one full winter and parts of two others. One test autumn and
  early winter cannot show that the skill repeats every year.
- It is one number for the whole city, not a forecast for a street or a
  monitor, and not health advice.
- Monitors drop in and out, so the citywide mean is not always over the same
  set. 2024 has 21 monitors and later years 39. The model learns the change from
  the latest day to the next, which limits the effect but does not remove it.

## Reporting rules

- MAE, bias and number of days for every method, pass or fail.
- By-month results are descriptive and never decide the reading.
- Anything not specified above is labelled exploratory.
- The test period is scored once. If a bug forces a second run, both results
  and the reason are reported.
