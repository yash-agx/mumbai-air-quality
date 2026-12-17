# Can tomorrow's citywide PM2.5 be forecast?

Rules fixed in advance in `preregistration_forecast.md`.

**Reading:** Forecastable, including on delayed data.

| version | method | days | MAE (µg/m³) | bias (µg/m³) |
|---|---|---:|---:|---:|
| A | persistence | 78 | 6.22 | -0.23 |
| A | model | 78 | 5.27 | -1.93 |
| A | no_weather | 78 | 5.81 | -2.94 |
| B | persistence | 72 | 9.40 | -1.25 |
| B | model | 72 | 7.54 | +0.21 |
| B | no_weather | 72 | 7.97 | -3.38 |

| version | against | MAE change | 95% interval | MAE lower by | verdict |
|---|---|---:|---|---:|---|
| A | persistence | -0.94 | -1.64 to -0.32 | 15.2% | pass |
| A | no_weather | -0.54 | -0.94 to -0.18 | 9.3% | secondary |
| B | persistence | -1.86 | -3.46 to -0.67 | 19.8% | pass |
| B | no_weather | -0.43 | -1.36 to +0.51 | 5.4% | secondary |

80% range covered 86% of days (version A).
80% range covered 88% of days (version B).

## By month (descriptive only)

| version | month | days | persistence MAE | model MAE |
|---|---|---:|---:|---:|
| A | 2026-09 | 29 | 2.67 | 2.34 |
| A | 2026-10 | 18 | 4.84 | 3.53 |
| A | 2026-11 | 23 | 11.32 | 9.65 |
| A | 2026-12 | 8 | 7.46 | 7.23 |
| B | 2026-09 | 26 | 4.89 | 4.05 |
| B | 2026-10 | 16 | 10.75 | 9.56 |
| B | 2026-11 | 23 | 11.61 | 8.48 |
| B | 2026-12 | 7 | 15.82 | 12.77 |

Weather forecasts: Open-Meteo.com, CC BY 4.0. PM2.5: CPCB via OpenAQ.
