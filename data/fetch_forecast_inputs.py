"""Prepare the inputs the forecast study needs (scripts/17_forecast.py).

Run directly: python data/fetch_forecast_inputs.py [--refresh]

Writes data/processed/pm25_extension.parquet   PM2.5 after the shipped record
       data/processed/weather_forecast.parquet weather as forecast 48 h ahead
       data/interim/pm25_2024_hourly.parquet  2024, from the CPCB exports that
                                              are already in data/raw/cpcb_2024

The shipped pm25_clean.parquet is read for its station list and never written.
data/fetch.py --refresh would slide its 18-month window forward and drop the
first months of the record every published result rests on, so the new months
go in their own file.
"""

import argparse
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
SHIPPED = PROCESSED / "pm25_clean.parquet"
EXTENSION = PROCESSED / "pm25_extension.parquet"
WEATHER = PROCESSED / "weather_forecast.parquet"
HOURLY_2024 = ROOT / "data" / "interim" / "pm25_2024_hourly.parquet"

# Starts a few days inside the shipped record, so the overlap can be compared.
EXT_START = datetime(2026, 8, 24, tzinfo=timezone.utc)
EXT_END = datetime(2026, 12, 15, tzinfo=timezone.utc)

WEATHER_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
WEATHER_MODEL = "gfs_seamless"
LAT, LON = 19.08, 72.88
WEATHER_START, WEATHER_END = "2024-01-01", "2026-12-15"
LEAD = "_previous_day2"
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation",
                "wind_speed_10m", "wind_direction_10m"]
MAX_MISSING = 0.05


def load_module(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def station_table(shipped):
    """One row per shipped monitor, with the name clean.py expects to split."""
    s = (shipped.groupby("station_id")
                .agg(lat=("lat", "first"), lon=("lon", "first"),
                     site=("site", "first"), agency=("agency", "first"))
                .reset_index())
    s["station_name"] = [f"{a} - {b}" if b else a
                         for a, b in zip(s["site"], s["agency"])]
    return s


def fetch_pm25(stations, start=EXT_START, end=EXT_END, skip_gone=False):
    fetch = load_module("aq_fetch", "data/fetch.py")
    key = fetch.get_key()
    frames, failed = [], []
    for i, st in enumerate(stations.itertuples(), 1):
        n = 0
        try:
            found = fetch.api_get(f"locations/{st.station_id}/sensors", key)
            for s in found.get("results", []):
                if s.get("parameter", {}).get("name") != fetch.POLLUTANT:
                    continue
                last = fetch.parse_ts((s.get("datetimeLast") or {}).get("utc"))
                if last is None or last < start:
                    continue
                rows = fetch.fetch_sensor(key, s["id"], start, end)
                if not rows:
                    continue
                part = pd.DataFrame(rows).drop_duplicates(subset=["timestamp"])
                part["station_id"] = st.station_id
                part["station_name"] = st.station_name
                part["lat"], part["lon"] = st.lat, st.lon
                frames.append(part)
                n += len(part)
        except (fetch.ApiUnavailable, requests.exceptions.HTTPError) as e:
            # A monitor OpenAQ no longer lists is simply not reporting. Any
            # other error means readings may exist that were not received.
            gone = getattr(getattr(e, "response", None), "status_code", None) == 404
            if gone and skip_gone:
                print(f"  {st.station_name}: no longer listed")
                continue
            failed.append(f"{st.station_name}: {e}")
        print(f"  [{i:>2}/{len(stations)}] {st.station_name[:44]:<44} {n:>6} hours")
    if failed:
        # A silently missing monitor would change the citywide mean.
        sys.exit("Some monitors failed, nothing written. Re-run.\n  "
                 + "\n  ".join(failed))
    if not frames:
        sys.exit("OpenAQ returned no readings for the new period.")
    raw = pd.concat(frames, ignore_index=True)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw["pollutant"] = fetch.POLLUTANT
    return raw


def build_2024():
    """Hourly 2024 readings through the satellite study's own loader."""
    cpcb = load_module("aq_cpcb_2024", "data/load_cpcb_2024.py")
    if not any(cpcb.SRC.glob("*.csv")):
        sys.exit(f"No CPCB exports in {cpcb.SRC.relative_to(ROOT)}. The rules "
                 "include 2024, so this does not carry on without it.")
    f24 = load_module("aq_fetch_2024", "data/fetch_2024.py")
    clean = load_module("aq_clean_2024", "data/clean.py")
    raw, _ = cpcb.read_files(f24.panel_stations())
    df, _ = clean.clean(raw)
    return df[["station_id", "timestamp", "value"]]


def overlap_report(shipped, ext):
    """The same station-hours pulled twice should agree."""
    both = shipped.merge(ext, on=["station_id", "timestamp"],
                         suffixes=("_old", "_new"))
    if both.empty:
        print("  no overlap with the shipped record to compare")
        return
    same = (both["value_old"] - both["value_new"]).abs() < 0.05
    print(f"  overlap: {len(both):,} station-hours, {100 * same.mean():.1f}% identical")


def parse_weather(payload):
    h = payload["hourly"]
    out = pd.DataFrame({"time": pd.to_datetime(h["time"], utc=True)})
    for v in WEATHER_VARS:
        out[v] = pd.to_numeric(pd.Series(h[v + LEAD]), errors="coerce")
    return out


def fetch_weather(start=WEATHER_START, end=WEATHER_END, max_missing=MAX_MISSING):
    r = requests.get(WEATHER_URL, timeout=120, params={
        "latitude": LAT, "longitude": LON, "models": WEATHER_MODEL,
        "start_date": start, "end_date": end,
        "hourly": ",".join(v + LEAD for v in WEATHER_VARS),
        "wind_speed_unit": "ms", "timezone": "UTC"})
    if not r.ok:
        sys.exit(f"Open-Meteo said {r.status_code}: {r.text[:300]}")
    w = parse_weather(r.json())
    missing = w[WEATHER_VARS].isna().mean()
    print((100 * missing).round(1).rename("% missing").to_string())
    if missing.max() > max_missing:
        sys.exit("Too much forecast weather is missing; nothing written.")
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    if HOURLY_2024.exists() and not args.refresh:
        print(f"Using cached {HOURLY_2024.name}")
    else:
        old = build_2024()
        HOURLY_2024.parent.mkdir(parents=True, exist_ok=True)
        old.to_parquet(HOURLY_2024, index=False)
        print(f"2024: {len(old):,} readings from {old['station_id'].nunique()} monitors")

    if WEATHER.exists() and not args.refresh:
        print(f"Using cached {WEATHER.name}")
    else:
        print("Weather forecasts from Open-Meteo...")
        w = fetch_weather()
        w.to_parquet(WEATHER, index=False)
        print(f"Wrote {len(w):,} hours to {WEATHER.name}")

    if EXTENSION.exists() and not args.refresh:
        print(f"Using cached {EXTENSION.name}")
        return
    shipped = pd.read_parquet(SHIPPED)
    stations = station_table(shipped)
    print(f"PM2.5 for {len(stations)} monitors from OpenAQ (a few minutes)...")
    clean = load_module("aq_clean_ext", "data/clean.py")
    ext, _ = clean.clean(fetch_pm25(stations))
    overlap_report(shipped, ext)
    ext = ext[ext["timestamp"] > shipped["timestamp"].max()]
    ext[["station_id", "timestamp", "value"]].to_parquet(EXTENSION, index=False)
    print(f"Wrote {len(ext):,} readings, {ext['timestamp'].min()} to "
          f"{ext['timestamp'].max()}, to {EXTENSION.name}")


if __name__ == "__main__":
    main()
