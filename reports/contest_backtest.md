# Two forecast models: back-test

Rules fixed in advance in `preregistration_contest.md`.

- **Winner:** no clear winner
- **Average of the two:** no clear gain
- **The app leads with:** first model
- **Second model useful on its own:** no
- **Days scored:** 72. On 21 more, the second model had a forecast and the first did not, or no latest value existed.

| forecast | average miss, MAE (µg/m³) | against no change | bias (µg/m³) |
|---|---:|---:|---:|
| no change | 9.40 |  | -1.25 |
| first model | 7.54 | 19.8% lower | +0.21 |
| second model | 7.60 | 19.2% lower | +3.38 |
| average of the two | 6.74 | 28.3% lower | +1.79 |

| comparison | MAE difference | 95% interval |
|---|---:|---|
| second model minus no change | -1.80 | -4.47 to +0.94 |
| second model minus first model | +0.06 | -1.73 to +2.19 |
| average of the two minus first model | -0.79 | -1.63 to +0.10 |

The 80% range held on 88% of days for the first model and 75% for the second. The correlation between their errors is 0.62; 1 would mean the same mistakes.

## By month (descriptive only)

| month | days | no change | first model | second model | average of the two |
|---|---:|---:|---:|---:|---:|
| 2026-09 | 26 | 4.89 | 4.05 | 3.09 | 3.50 |
| 2026-10 | 16 | 10.75 | 9.56 | 14.40 | 10.06 |
| 2026-11 | 23 | 11.61 | 8.48 | 7.87 | 7.08 |
| 2026-12 | 7 | 15.82 | 12.77 | 7.90 | 10.07 |

Weather forecasts: Open-Meteo.com, CC BY 4.0. PM2.5: CPCB via OpenAQ.
