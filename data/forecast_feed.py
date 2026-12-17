"""Read the daily citywide forecast for the app.

scripts/20_publish_forecast.py publishes it to the forecast-data branch once a
day. Never raises: the map has to draw whether or not a forecast exists.
"""

from numbers import Real

import pandas as pd
import requests

URL = ("https://raw.githubusercontent.com/yash-agx/mumbai-air-quality/"
       "forecast-data/forecast_latest.json")
SECOND_URL = URL.replace("forecast-data/", "forecast-data/second/")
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


def choose(first, payload, now):
    """The one forecast to show.

    `payload` is the second model's. It carries the contest result, which names
    the leader. Anything missing or odd leaves the first model in charge.
    """
    second = current(payload, now) if payload else None
    contest = payload.get("contest") if payload else None
    if not (second and second["ok"] and isinstance(contest, dict)):
        return first
    lead = contest.get("lead")
    if first and first["ok"] and first["day"] == second["day"]:
        if lead == "average":
            return first | {k: (first[k] + second[k]) / 2
                            for k in ("value", "low", "high")}
        return second if lead == "second" else first
    # On its own, the second model is shown only if it leads.
    newer = first and first["ok"] and first["day"] > second["day"]
    return second if lead == "second" and not newer else first
