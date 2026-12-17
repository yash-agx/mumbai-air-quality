"""Issue one real forecast with the frozen version B model.

    python scripts/19_daily_forecast.py --out some/folder

Runs every evening from .github/workflows/forecast.yml. Uses the same code,
delay and weather series as the scored test, so what the app shows is what was
tested. Writes

  forecast_latest.json   what the app reads
  forecast_log.csv       every forecast with the time it was made, never edited
                         afterwards, so live accuracy can be checked later

If there is not enough data it says so instead of guessing.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VERSION = "B"
ISSUE_HOUR = 19
# Enough for both 24 h input windows plus a day for the stuck-sensor check.
CONTEXT_H = 96
LOG_COLUMNS = ["target_day", "issued_at", "status", "value", "low", "high",
               "latest", "readings_to", "monitors"]


def load_module(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def schedule(now, delay_h):
    """(target day, last hour of PM2.5 used) for a run at `now`.

    The issue day only turns over at 19:00 IST, so a late run still makes the
    forecast it was scheduled to make.
    """
    issue = (now.tz_convert("Asia/Kolkata") - pd.Timedelta(hours=ISSUE_HOUR)).normalize()
    newest = issue + pd.Timedelta(hours=17, minutes=30) - pd.Timedelta(hours=delay_h)
    return issue.tz_localize(None) + pd.Timedelta(days=1), newest.tz_convert("UTC")


def make_forecast(fc, readings, weather, fitted, target, newest):
    """The frozen model's forecast for `target`, or the reason there is none."""
    readings = readings[readings["timestamp"] <= newest]
    if readings.empty:
        return {"target_day": f"{target:%Y-%m-%d}", "monitors": 0,
                "readings_to": newest.isoformat(), "status": "unavailable",
                "reason": "no monitor reported in the hours it needs"}
    wide = fc.hourly_panel(readings)
    monitors = int((wide.loc[newest - pd.Timedelta(hours=23):].notna().sum()
                    >= fc.MIN_HOURS_24).sum())
    out = {"target_day": f"{target:%Y-%m-%d}", "monitors": monitors,
           "readings_to": newest.isoformat()}

    # build_table keeps only days with a known target. Tomorrow has none, so a
    # placeholder stands in for it; it is never an input and never reported.
    day = pd.date_range(target + pd.Timedelta(minutes=30), periods=24, freq="h",
                        tz="Asia/Kolkata").tz_convert("UTC")
    wide = wide.reindex(pd.date_range(wide.index.min(), day[-1], freq="h"))
    wide.loc[day] = 1.0
    table = fc.build_table(wide, weather, fc.DELAY_H[VERSION])
    if target not in table.index:
        return {**out, "status": "unavailable", "reason": why_not(wide, newest)}

    model = fitted[VERSION]["model"]
    row = table.loc[[target]]
    value = float(fc.predict(model, row)[0])
    low, high = value * np.exp(model["range80"])
    return {**out, "status": "ok", "value": round(value, 1), "low": round(low, 1),
            "high": round(high, 1), "latest": round(float(row["latest"].iloc[0]), 1)}


def why_not(wide, newest):
    """Plain reason for a missing forecast. Both 24 h input windows count."""
    needed = wide.reindex(pd.date_range(newest - pd.Timedelta(hours=47), newest,
                                        freq="h"))
    silent = int((needed.notna().sum(axis=1) == 0).sum())
    if silent:
        return (f"the whole monitor network was silent for {silent} of the 48 "
                f"hours it needs")
    return "too few monitors reported, or the weather forecast is missing"


def read_log(out_dir):
    path = out_dir / "forecast_log.csv"
    return (pd.read_csv(path, dtype=str) if path.exists()
            else pd.DataFrame(columns=LOG_COLUMNS))


def already_issued(out_dir, target_day):
    log = read_log(out_dir)
    return bool(((log["target_day"] == target_day) & (log["status"] == "ok")).any())


def save(out_dir, result):
    """Write the latest forecast; log each target day once."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if already_issued(out_dir, result["target_day"]):
        return False
    log = read_log(out_dir)
    row = pd.DataFrame([{c: result.get(c, "") for c in LOG_COLUMNS}]).astype(str)
    pd.concat([log, row], ignore_index=True).to_csv(
        out_dir / "forecast_log.csv", index=False)
    (out_dir / "forecast_latest.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8")
    return True


def main():
    ap = argparse.ArgumentParser()
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--out", type=Path)
    where.add_argument("--check-day", metavar="YYYY-MM-DD",
                       help="print the forecast for a past day, saving nothing")
    args = ap.parse_args()

    inp = load_module("aq_forecast_inputs", "data/fetch_forecast_inputs.py")
    fc = load_module("aq_forecast", "scripts/17_forecast.py")
    clean = load_module("aq_clean", "data/clean.py")
    fitted = json.loads(fc.MODEL.read_text(encoding="utf-8"))

    now = pd.Timestamp.now(tz="UTC")
    if args.check_day:
        now = (pd.Timestamp(args.check_day, tz="Asia/Kolkata")
               - pd.Timedelta(hours=4)).tz_convert("UTC")
    target, newest = schedule(now, fc.DELAY_H[VERSION])
    print(f"Forecast for {target:%d %b %Y}, readings up to {newest}")

    if args.out and already_issued(args.out, f"{target:%Y-%m-%d}"):
        print("Already issued; keeping that forecast.")
        return

    stations = inp.station_table(pd.read_parquet(inp.SHIPPED))
    raw = inp.fetch_pm25(stations, (newest - pd.Timedelta(hours=CONTEXT_H)).to_pydatetime(),
                         (newest + pd.Timedelta(hours=1)).to_pydatetime(), skip_gone=True)
    # Cut before cleaning, so the screens cannot react to a later reading.
    raw = raw[raw["timestamp"].dt.floor("h") <= newest]
    readings = raw if raw.empty else clean.clean(raw)[0]
    weather = inp.fetch_weather(f"{target - pd.Timedelta(days=1):%Y-%m-%d}",
                                f"{target:%Y-%m-%d}", max_missing=1.0)
    result = make_forecast(fc, readings, weather, fitted, target, newest)
    result["issued_at"] = now.floor("s").isoformat()
    if args.out:
        save(args.out, result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
