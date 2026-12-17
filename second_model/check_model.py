"""Format and safety check. It says nothing about how good the model is.

    python check_model.py
"""

import ast
import json
import time
from pathlib import Path

import pandas as pd

from contest_inputs import inputs_for

HERE = Path(__file__).resolve().parent
OUT = HERE / "submission"
ALLOWED = {"numpy", "pandas", "math", "json"}


def load():
    r = pd.read_csv(HERE / "data" / "readings.csv.gz", parse_dates=["timestamp"])
    w = pd.read_csv(HERE / "data" / "weather.csv.gz", parse_dates=["time"])
    return r, w


def valid(x):
    return x is None or (set(x) == {"value", "low", "high"}
                         and all(type(v) is float for v in x.values())
                         and 0 < x["low"] <= x["value"] <= x["high"] < 1000)


def main():
    source = (OUT / "second_model.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                 else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for n in names:
            assert n.split(".")[0] in ALLOWED, f"import not allowed: {n}"
    params_file = OUT / "second_model.json"
    assert params_file.stat().st_size < 5_000_000, "parameters over 5 MB"
    params = json.loads(params_file.read_text(encoding="utf-8"))
    ns = {"__name__": "second_model"}
    exec(compile(source, "second_model.py", "exec"), ns)
    forecast = ns["forecast"]

    readings, weather = load()
    days = pd.date_range("2025-04-01", "2026-08-26", freq="9D")
    made, start = 0, time.time()
    for day in days:
        r, w = inputs_for(readings, weather, day)
        a = forecast(r.copy(), w.copy(), day, params)
        assert valid(a), f"{day:%Y-%m-%d}: bad output {a}"
        assert a == forecast(r.copy(), w.copy(), day, params), "not repeatable"
        shuffled = r.sample(frac=1, random_state=0)
        b = forecast(shuffled, w.copy(), day, params)
        assert (a is None) == (b is None) and (
            a is None or abs(a["value"] - b["value"]) < 1e-6), "depends on row order"
        made += a is not None
    each = (time.time() - start) / len(days) / 3

    r, w = inputs_for(readings, weather, "2026-01-20")
    last = r["timestamp"].max()
    few = r[r["station_id"].isin(sorted(r["station_id"].unique())[:3])]
    cases = {"no readings": (r.iloc[:0], w), "no weather": (r, w.iloc[:0]),
             "three monitors": (few, w),
             "last 30 h missing": (r[r["timestamp"] < last - pd.Timedelta(hours=30)], w),
             "weather all blank": (r, w.assign(**{c: float("nan") for c in w.columns[1:]}))}
    for name, (a, b) in cases.items():
        out = forecast(a.copy(), b.copy(), pd.Timestamp("2026-01-20"), params)
        assert valid(out), f"{name}: bad output {out}"
        print(f"{name:<20} {out}")
    for name in ("train_second_model.py", "NOTES.md"):
        assert (OUT / name).exists(), f"missing {name}"
    print(f"\nPASS. Forecast made on {made} of {len(days)} sampled days, "
          f"{1000 * each:.0f} ms each.")


if __name__ == "__main__":
    main()
