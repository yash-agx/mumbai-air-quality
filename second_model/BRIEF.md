# Build the second forecast model

Another model already forecasts tomorrow's citywide PM2.5 in Mumbai. Build a
rival to it, independently. Both will then be scored on the same days, and so
will the average of the two. A rival that thinks differently is worth more than
a copy with small changes.

## The task

Each evening at 19:00 IST, forecast the mean PM2.5 over the whole city for the
next IST calendar day, in µg/m³. The PM2.5 feed runs late, so the newest reading
available is from 17:30 IST, 72 hours before the 17:30 on the evening of issue.
The weather input is a real forecast, not what happened afterwards.

## What is in the pack

| file | content |
|---|---|
| `data/readings.csv.gz` | hourly PM2.5: station_id, timestamp (UTC), value |
| `data/weather.csv.gz` | hourly weather as forecast 48 h ahead. Wind in m/s, and the direction it comes from. One point in the city |
| `data/targets.csv` | day, target, baseline. `target` is the number to predict. `baseline` is the latest 24 h mean available at issue time, blank if too few monitors reported |
| `data/stations.csv` | station names and positions |
| `contest_inputs.py` | `inputs_for()` cuts out exactly what is available for a day: 15 days of each input. Build every feature from its output and nothing else |
| `check_model.py` | format check. It must print PASS |

The target is the mean over monitors of each monitor's daily mean. A monitor
counts with at least 18 hours, a day with at least 10 monitors. Some hours and
some whole days are missing across the network.

## Rules

1. Use only the data in this pack. It stops at 26 August 2026. Do not search
   for or download later Mumbai PM2.5, and do not open the project's repository
   or app. Later months are the exam.
2. Judge ideas by forecasting forward in time: fit on the past, predict a later
   block, and leave a gap of at least 4 days between them. Never use random
   splits. Compare with `baseline` on the same days, by mean absolute error.
3. There are only about 450 usable days and one full winter. Prefer a model that
   holds up in every block over the best single score. Keep count of how many
   variants you try, and report the count.
4. Any method is allowed for training. The forecast code itself may import only
   numpy, pandas, math and json, with every fitted number in a JSON file under
   5 MB. No pickles.
5. Missing data is normal. Handle it, or return `None` when a forecast would be
   a guess. Forecasting sensibly on days with gaps is a real advantage.
6. Plain, short code that a school student can explain. No AI tool or company
   names in any file.

## Deliver

A folder `submission/` with exactly these files:

- `second_model.py` with
  `forecast(readings, weather, target_day, params) -> {"value", "low", "high"} or None`.
  Plain Python floats; `low` to `high` is an 80% range. `target_day` is a
  timezone-free Timestamp. No file or network access.
- `second_model.json`: the fitted numbers
- `train_second_model.py`: rebuilds the JSON from this pack, fixed seed
- `NOTES.md`, under one page: the idea, why it suits this problem, the
  forward-in-time error against the baseline for each block, how many variants
  were tried, how often the 80% range held, and the two most likely ways it fails

Run `python check_model.py` and fix problems until it prints PASS. Then zip the
folder as `submission.zip`.
