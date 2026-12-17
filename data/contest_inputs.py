"""What the second forecast model is allowed to see for one target day.

The same function cuts the inputs in training, in the back-test and in the
daily run, so the second model can never be handed a later reading.
"""

import pandas as pd

IST = "Asia/Kolkata"
DELAY_H = 72
HISTORY_DAYS = 15


def newest_reading(target_day):
    """Last hour of PM2.5 allowed: 17:30 IST on the day before, minus 72 h."""
    issue = pd.Timestamp(target_day).normalize() - pd.Timedelta(days=1)
    stamp = issue + pd.Timedelta(hours=17, minutes=30) - pd.Timedelta(hours=DELAY_H)
    return stamp.tz_localize(IST).tz_convert("UTC")


def inputs_for(readings, weather, target_day):
    """(readings, weather) available when the forecast for target_day is made."""
    day = pd.Timestamp(target_day).normalize()
    newest = newest_reading(day)
    r = readings[(readings["timestamp"] <= newest)
                 & (readings["timestamp"] > newest - pd.Timedelta(days=HISTORY_DAYS))]
    end = (day + pd.Timedelta(days=1)).tz_localize(IST)
    w = weather[(weather["time"] < end)
                & (weather["time"] >= end - pd.Timedelta(days=HISTORY_DAYS))]
    return r.reset_index(drop=True), w.reset_index(drop=True)
