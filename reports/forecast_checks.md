# Robustness checks on the forecast (exploratory)

Added after scoring, following a code review. The result in [`forecast.md`](forecast.md) is unchanged.

| version | check | days | persistence MAE | model MAE | MAE lower by | 95% interval |
|---|---|---:|---:|---:|---:|---|
| A | 7-day calendar blocks | 78 | 6.22 | 5.27 | 15.2% | -1.62 to -0.31 |
| A | 14-day calendar blocks | 78 | 6.22 | 5.27 | 15.2% | -1.57 to -0.38 |
| A | 21-day calendar blocks | 78 | 6.22 | 5.27 | 15.2% | -1.58 to -0.43 |
| A | days shared by A and B | 63 | 5.85 | 4.59 | 21.5% | -2.53 to -0.40 |
| A | penalty re-chosen without the fold-edge days | 78 | 6.22 | 5.27 | 15.2% | -1.62 to -0.31 |
| B | 7-day calendar blocks | 72 | 9.40 | 7.54 | 19.8% | -3.55 to -0.46 |
| B | 14-day calendar blocks | 72 | 9.40 | 7.54 | 19.8% | -3.48 to -0.54 |
| B | 21-day calendar blocks | 72 | 9.40 | 7.54 | 19.8% | -3.29 to -0.64 |
| B | days shared by A and B | 63 | 9.19 | 7.67 | 16.5% | -3.33 to -0.02 |
| B | penalty re-chosen without the fold-edge days | 72 | 9.40 | 7.54 | 19.8% | -3.55 to -0.46 |

- Version A: penalty 316.228 frozen, 316.228 re-chosen.
- Version A: 0 infinite inputs in training or test.
- Version B: penalty 316.228 frozen, 316.228 re-chosen.
- Version B: 0 infinite inputs in training or test.
