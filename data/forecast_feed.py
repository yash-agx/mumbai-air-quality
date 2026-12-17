"""Read the daily citywide forecast for the app.

.github/workflows/forecast.yml publishes it to the forecast-data branch once a
day. Never raises: the map has to draw whether or not a forecast exists.
"""

from numbers import Real

import pandas as pd
import requests

URL = ("https://raw.githubusercontent.com/yash-agx/mumbai-air-quality/"
       "forecast-data/forecast_latest.json")
TIMEOUT = 6
# The same ceiling data/clean.py puts on a reading.
MAX_PM25 = 1000


def fetch(url=URL):
    try:
        r = requests.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        payload = r.json()
    except (requests.exceptions.RequestException, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def current(payload, now):
    """The forecast with its day as today or tomorrow, or None if it is old."""
    try:
        day = pd.Timestamp(payload["target_day"])
        ahead = (day - now.tz_convert("Asia/Kolkata").tz_localize(None).normalize()).days
        if ahead not in (0, 1):
            return None
        out = {"day": day, "label": ("Today", "Tomorrow")[ahead],
               "ok": payload["status"] == "ok", "reason": payload.get("reason")}
        if out["ok"]:
            for k in ("value", "low", "high"):
                if isinstance(payload[k], bool) or not isinstance(payload[k], Real):
                    return None
                out[k] = float(payload[k])
            if not 0 < out["low"] <= out["value"] <= out["high"] < MAX_PM25:
                return None
            out["readings_to"] = pd.Timestamp(payload["readings_to"]).tz_convert(
                "Asia/Kolkata")
            if pd.isna(out["readings_to"]):
                return None
        elif not isinstance(out["reason"], str):
            return None
        return out
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
