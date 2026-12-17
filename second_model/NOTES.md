# Tomorrow’s city mean

The newest PM reading is already three days old at issue. I find past days
with similar forecast wind, rain, temperature, daily temperature range and
humidity, averaging the issue and target dates. A weighted ridge regression
estimates log PM near that weather. The 15th neighbour sets the distance
scale. I cap the adjustment at ±0.30 log units to limit extrapolation.
In low pollution with wind from the west, the latest usable 24-hour mean
gets up to 80% weight because clean conditions can persist.

## Forward tests

I refit before each block, leaving four full calendar days out. All features
come from inputs_for. Rebuilt targets and available baselines matched within
rounding. MAE in µg/m³ uses paired days only. Coverage uses all known targets.

| Block | Paired | Baseline | Model | 80% hits |
|---|---:|---:|---:|---:|
| Jul–Aug 2025 | 59 | 2.80 | 2.62 | 54/61 |
| Sep–Oct | 58 | 12.52 | 6.71 | 45/60 |
| Nov–Dec | 57 | 10.79 | 9.33 | 42/59 |
| Jan–Feb 2026 | 32 | 13.67 | 5.88 | 32/41 |
| Mar–Apr | 58 | 11.77 | 7.19 | 38/59 |
| May–Jun | 52 | 3.49 | 2.76 | 52/56 |
| Jul–26 Aug | 57 | 2.36 | 2.21 | 49/57 |
| Total | 373 | 7.89 | 5.23 | 312/393 |

I tried 19 variants excluding the baseline (1 PM median, 2 neighbour rules,
1 tree ensemble, 3 linear ridge, 1 kernel ridge, 6 locally weighted methods,
4 recent PM windows and the final capped fit). These blocks guided selection.
Every block still improved after removing its most favourable seven consecutive
scored observations. The final fit uses all 503 targets.

The range uses the 80th percentile of absolute log errors from monthly
forward tests inside each training period. Coverage was 79.4%. With no usable
weather I use PM alone and its historical error percentile. One weather day
with 18 valid hours per variable suffices. Missing latest PM falls back to
the median of usable earlier windows within ten days, then weather alone.
Neither input means abstain. MAE on 20 baseline gaps was 7.32.

## Two likely failures

1. Sudden emissions spikes can escape both inputs. On 20 Oct 2025 the model
   gave 46.4 against 111.6.
2. Seasonal transitions can make past weather matches misleading. The range
   covered only 64.4% in March–April, with just one winter available.
