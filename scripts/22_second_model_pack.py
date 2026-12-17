"""Make the data pack the second forecast model was built from.

    python scripts/22_second_model_pack.py OUT_FOLDER

Everything stops at the end of 26 August 2026, the last training day of the
first model, so the pack cannot give away the test months.
"""

import importlib.util
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
END = pd.Timestamp("2026-08-27", tz="Asia/Kolkata")
WEATHER_START = pd.Timestamp("2025-02-12", tz="UTC")


def load_module(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(fc, contest_inputs):
    shipped = pd.read_parquet(fc.SHIPPED)
    readings = shipped.loc[shipped["timestamp"] < END,
                           ["station_id", "timestamp", "value"]]
    weather = pd.read_parquet(fc.WEATHER)
    weather = weather[(weather["time"] >= WEATHER_START) & (weather["time"] < END)]

    wide = fc.hourly_panel(readings)
    m24 = fc.city_window(wide, 24, fc.MIN_HOURS_24)
    local = wide.index.tz_convert(fc.IST)
    end = local.hour == 23
    target = pd.Series(m24[end].to_numpy(),
                       index=local[end].tz_localize(None).normalize()).dropna()
    newest = [contest_inputs.newest_reading(d) for d in target.index]
    targets = pd.DataFrame({"target": target, "baseline": m24.reindex(newest).to_numpy()})
    stations = shipped.groupby("station_id")[["site", "lat", "lon"]].first()
    return readings, weather, targets.round(3).rename_axis("day"), stations


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    fc = load_module("aq_forecast", "scripts/17_forecast.py")
    contest_inputs = load_module("aq_contest_inputs", "data/contest_inputs.py")
    readings, weather, targets, stations = build(fc, contest_inputs)
    (out / "data").mkdir(parents=True, exist_ok=True)
    readings.to_csv(out / "data" / "readings.csv.gz", index=False)
    weather.to_csv(out / "data" / "weather.csv.gz", index=False)
    targets.to_csv(out / "data" / "targets.csv")
    stations.to_csv(out / "data" / "stations.csv")
    shutil.copy(ROOT / "data" / "contest_inputs.py", out)
    for name in ("BRIEF.md", "check_model.py"):
        shutil.copy(ROOT / "second_model" / name, out)
    print(f"{len(targets)} target days up to {targets.index.max():%d %b %Y} in {out}")


if __name__ == "__main__":
    main()
