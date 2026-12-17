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
    """The forecast to lead with, and the other numbers to mention.

    `payload` is the second model's. It carries the contest result, which names
    the leader. Anything missing or odd leaves the first model in charge.
    """
    second = current(payload, now) if payload else None
    contest = payload.get("contest") if payload else None
    if not (second and second["ok"] and isinstance(contest, dict)
            and contest.get("useful") is True):
        return first
    lead = contest.get("lead")
    try:
        test = {"days": int(contest["days"]), "mae": float(contest["mae"]),
                "gain": float(contest["gain"])}
    except (KeyError, TypeError, ValueError):
        return first
    if not (first and first["ok"] and first["day"] == second["day"]):
        # The second model can only stand in if it leads on its own merit.
        newer = first and first["ok"] and first["day"] > second["day"]
        return second | {"lead": "second", "test": test} if (
            lead == "second" and not newer) else first
    both = {k: (first[k] + second[k]) / 2 for k in ("value", "low", "high")}
    numbers = {"first": first["value"], "second": second["value"],
               "average": both["value"]}
    chosen = {"second": second, "average": first | both}.get(lead, first)
    return chosen | {"lead": lead if lead in numbers else "first",
                     "test": test, "contest": numbers}
