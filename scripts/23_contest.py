"""Two forecast models on the same days (reports/preregistration_contest.md).

    python scripts/23_contest.py backtest          score Sep to Dec 2026, once
    python scripts/23_contest.py daily --out DIR   issue tonight's second forecast
    python scripts/23_contest.py score             score the live days, once

`daily` is run by scripts/20_publish_forecast.py. It keeps its own log in
DIR/second, so the first model's log is never touched.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SECOND = ROOT / "second_model"
REPORTS = {"backtest": ROOT / "reports" / "contest_backtest.md",
           "live": ROOT / "reports" / "contest_live.md"}
LOCK = ROOT / "second_model" / "locked.json"
LIVE_START = pd.Timestamp("2026-12-20")
LOG_URL = ("https://raw.githubusercontent.com/yash-agx/mumbai-air-quality/"
           "forecast-data/second/forecast_log.csv")
MIN_GAIN, MIN_DAYS = 0.05, 60
NAMES = {"persistence": "no change", "first": "first model",
         "second": "second model", "average": "average of the two"}


def load_module(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- second model

def fingerprint(folder=SECOND):
    h = hashlib.sha256()
    for name in ("second_model.py", "second_model.json"):
        # Git on Windows can change line endings without changing the model.
        h.update((folder / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def locked():
    """The back-test's record of the model, or stop if the model has changed."""
    if not LOCK.exists():
        sys.exit("Run the backtest stage first.")
    record = json.loads(LOCK.read_text(encoding="utf-8"))
    if record["sha256"] != fingerprint():
        sys.exit("second_model/ is not the version that was back-tested.")
    return record


def second_forecast(model, params, inputs, readings, weather, day):
    """The second model's answer, checked, from only what it may see."""
    out = model.forecast(*inputs.inputs_for(readings, weather, day), day, params)
    if out is None:
        return None
    v, lo, hi = (float(out[k]) for k in ("value", "low", "high"))
    if not 0 < lo <= v <= hi < 1000:
        raise ValueError(f"second model gave {out} for {day:%Y-%m-%d}")
    return {"value": v, "low": lo, "high": hi}


def load_second():
    return (load_module("aq_second_model", "second_model/second_model.py"),
            json.loads((SECOND / "second_model.json").read_text(encoding="utf-8")),
            load_module("aq_contest_inputs", "data/contest_inputs.py"))


# ---------------------------------------------------------------- scoring

def compare(first, second, actual, start, end, bootstrap):
    """Score both models and their mean on the days they share."""
    d = pd.DataFrame({"actual": actual, "persistence": first["latest"],
                      "first": first["value"], "second": second["value"]}).dropna()
    d["average"] = (d["first"] + d["second"]) / 2
    extra = len(second.join(actual.rename("actual"), how="inner").index.difference(d.index))
    res = {"days": len(d), "extra": extra}
    if len(d) < MIN_DAYS:
        return {**res, "useful": False, "winner": "no verdict (too few days)",
                "average": "no verdict (too few days)"}, d

    err = d[list(NAMES)].sub(d["actual"], axis=0)
    mae = err.abs().mean()

    def versus(a, b):
        diff = err[a].abs() - err[b].abs()
        lo, hi = bootstrap(diff, start, end, 7)
        return {"diff": float(diff.mean()), "lo": float(lo), "hi": float(hi)}

    better = "first" if mae["first"] <= mae["second"] else "second"
    pairs = {("second", "persistence"): versus("second", "persistence"),
             ("second", "first"): versus("second", "first"),
             ("average", better): versus("average", better)}
    useful = (mae["second"] <= (1 - MIN_GAIN) * mae["persistence"]
              and pairs["second", "persistence"]["hi"] < 0)
    v = pairs["second", "first"]
    clear = v["hi"] < 0 or v["lo"] > 0
    held = {k: float(d["actual"].between(f.loc[d.index, "low"], f.loc[d.index, "high"]).mean())
            for k, f in (("first", first), ("second", second))}
    return {**res, "mae": mae.to_dict(), "bias": err.mean().to_dict(), "pairs": pairs,
            "held": held, "similar": float(err["first"].corr(err["second"])),
            "useful": bool(useful),
            "winner": NAMES[better] if clear else "no clear winner",
            "average": ("helps" if pairs["average", better]["hi"] < 0
                        else "no clear gain")}, d


def leader(r, current="first"):
    """Which forecast the app should lead with. Too close to call: no change."""
    if r["average"] == "helps":
        return "average"
    if r["winner"] == NAMES["second"]:
        return "second" if r["useful"] else current
    return "first" if r["winner"] == NAMES["first"] else current


def lock(r, lead):
    """What the daily run and the app need to know about the latest result."""
    record = {"sha256": fingerprint(), "useful": r["useful"], "lead": lead}
    if "mae" in r:
        record |= {"days": r["days"], "mae": round(r["mae"][lead], 2),
                   "gain": round(1 - r["mae"][lead] / r["mae"]["persistence"], 3)}
    LOCK.write_text(json.dumps(record, indent=1), encoding="utf-8")


def report(title, r, d, lead):
    L = [f"# {title}", "", "Rules fixed in advance in `preregistration_contest.md`.", "",
         f"- **Winner:** {r['winner']}",
         f"- **Average of the two:** {r['average']}",
         f"- **The app leads with:** {NAMES[lead]}",
         f"- **Second model useful on its own:** {'yes' if r['useful'] else 'no'}",
         f"- **Days scored:** {r['days']}. On {r['extra']} more, the second model "
         "had a forecast and the first did not, or no latest value existed.", ""]
    if "mae" not in r:
        return "\n".join(L)
    L += ["| forecast | average miss, MAE (µg/m³) | against no change | bias (µg/m³) |",
          "|---|---:|---:|---:|"]
    for k, name in NAMES.items():
        gain = 100 * (1 - r["mae"][k] / r["mae"]["persistence"])
        L.append(f"| {name} | {r['mae'][k]:.2f} | "
                 f"{'' if k == 'persistence' else f'{gain:.1f}% lower' if gain >= 0 else f'{-gain:.1f}% higher'}"
                 f" | {r['bias'][k]:+.2f} |")
    L += ["", "| comparison | MAE difference | 95% interval |", "|---|---:|---|"]
    for (a, b), v in r["pairs"].items():
        L.append(f"| {NAMES[a]} minus {NAMES[b]} | {v['diff']:+.2f} | "
                 f"{v['lo']:+.2f} to {v['hi']:+.2f} |")
    L += ["", f"The 80% range held on {100 * r['held']['first']:.0f}% of days for the first "
          f"model and {100 * r['held']['second']:.0f}% for the second. The correlation "
          f"between their errors is {r['similar']:.2f}; 1 would mean the same mistakes.",
          "", "## By month (descriptive only)", "",
          "| month | days | " + " | ".join(NAMES.values()) + " |", "|---|" + "---:|" * 5]
    for month, g in d.groupby(d.index.strftime("%Y-%m")):
        m = g[list(NAMES)].sub(g["actual"], axis=0).abs().mean()
        L.append(f"| {month} | {len(g)} | " + " | ".join(f"{x:.2f}" for x in m) + " |")
    return "\n".join([*L, "", "Weather forecasts: Open-Meteo.com, CC BY 4.0. "
                              "PM2.5: CPCB via OpenAQ.", ""])


def finish(stage, title, r, d, lead):
    text = report(title, r, d, lead)
    REPORTS[stage].write_text(text, encoding="utf-8")
    d.round(2).rename_axis("day").to_csv(REPORTS[stage].with_suffix(".csv"))
    print(text)


# ---------------------------------------------------------------- stages

def first_backtest(fc, wide, weather):
    """The frozen first model on every test day it can forecast."""
    fitted = json.loads(fc.MODEL.read_text(encoding="utf-8"))["B"]["model"]
    t = fc.build_table(wide, weather, fc.DELAY_H["B"]).loc[fc.TEST_START:fc.TEST_END]
    value = fc.predict(fitted, t)
    lo, hi = np.exp(fitted["range80"])
    return pd.DataFrame({"value": value, "low": value * lo, "high": value * hi,
                         "latest": t["latest"]}, index=t.index)


def backtest():
    if REPORTS["backtest"].exists() or LOCK.exists():
        sys.exit("The back-test has been run. It is scored once.")
    fc = load_module("aq_forecast", "scripts/17_forecast.py")
    live = load_module("aq_live", "scripts/21_score_live.py")
    checks = load_module("aq_forecast_checks", "scripts/18_forecast_checks.py")
    cols = ["station_id", "timestamp", "value"]
    readings = pd.concat([pd.read_parquet(p)[cols] for p in (fc.SHIPPED, fc.EXTENSION)])
    weather = pd.read_parquet(fc.WEATHER)
    wide = fc.hourly_panel(readings)

    model, params, inputs = load_second()
    rows = {}
    for day in pd.date_range(fc.TEST_START, fc.TEST_END):
        out = second_forecast(model, params, inputs, readings, weather, day)
        if out:
            rows[day] = out
    second = pd.DataFrame.from_dict(rows, orient="index", columns=["value", "low", "high"])
    r, d = compare(first_backtest(fc, wide, weather), second,
                   live.daily_actual(fc, wide), fc.TEST_START, fc.TEST_END,
                   checks.calendar_bootstrap)
    finish("backtest", "Two forecast models: back-test", r, d, leader(r))
    lock(r, leader(r))


def daily(out_dir):
    record = locked()
    issue = load_module("aq_daily", "scripts/19_daily_forecast.py")
    target, newest = issue.schedule(pd.Timestamp.now(tz="UTC"), 72)
    folder = out_dir / "second"
    if issue.already_issued(folder, f"{target:%Y-%m-%d}"):
        print("Second forecast already issued.")
        return
    inp = load_module("aq_forecast_inputs", "data/fetch_forecast_inputs.py")
    clean = load_module("aq_clean", "data/clean.py")
    model, params, inputs = load_second()
    if inputs.newest_reading(target) != newest:
        sys.exit("The two models would not get the same readings.")

    history = pd.Timedelta(days=inputs.HISTORY_DAYS)
    stations = inp.station_table(pd.read_parquet(inp.SHIPPED))
    raw = inp.fetch_pm25(stations, (newest - history).to_pydatetime(),
                         (newest + pd.Timedelta(hours=1)).to_pydatetime(), skip_gone=True)
    raw = raw[raw["timestamp"].dt.floor("h") <= newest]
    readings = raw if raw.empty else clean.clean(raw)[0]
    weather = inp.fetch_weather(f"{target - history:%Y-%m-%d}", f"{target:%Y-%m-%d}",
                                max_missing=1.0)
    out = second_forecast(model, params, inputs,
                          readings[["station_id", "timestamp", "value"]], weather, target)
    result = {"target_day": f"{target:%Y-%m-%d}", "readings_to": newest.isoformat(),
              "issued_at": pd.Timestamp.now(tz="UTC").floor("s").isoformat(),
              "contest": {k: v for k, v in record.items() if k != "sha256"}}
    if out:
        result |= {"status": "ok", **{k: round(v, 1) for k, v in out.items()}}
    else:
        result |= {"status": "unavailable", "reason": "too little data for the second model"}
    issue.save(folder, result)
    print(json.dumps(result, indent=1))


def score():
    live = load_module("aq_live", "scripts/21_score_live.py")
    if pd.Timestamp.now(tz="UTC") < live.SCORE_FROM:
        sys.exit(f"The live days are scored on or after {live.SCORE_FROM:%d %B %Y}.")
    if REPORTS["live"].exists():
        sys.exit("Already scored.")
    record = locked()
    fc = load_module("aq_forecast", "scripts/17_forecast.py")
    checks = load_module("aq_forecast_checks", "scripts/18_forecast_checks.py")
    inp = load_module("aq_forecast_inputs", "data/fetch_forecast_inputs.py")
    clean = load_module("aq_clean", "data/clean.py")
    first, second = (live.sort_log(pd.read_csv(url))[0].loc[LIVE_START:]
                     for url in (live.LOG_URL, LOG_URL))
    raw = inp.fetch_pm25(
        inp.station_table(pd.read_parquet(inp.SHIPPED)),
        (LIVE_START - pd.Timedelta(days=2)).tz_localize("UTC").to_pydatetime(),
        (live.END + pd.Timedelta(days=1)).tz_localize("UTC").to_pydatetime(), skip_gone=True)
    actual = live.daily_actual(fc, fc.hourly_panel(clean.clean(raw)[0]))
    r, d = compare(first, second[["value", "low", "high"]], actual, LIVE_START, live.END,
                   checks.calendar_bootstrap)
    lead = leader(r, record["lead"])
    finish("live", "Two forecast models: live result", r, d, lead)
    if r["days"] >= MIN_DAYS:
        lock(r, lead)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["backtest", "daily", "score"])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.stage == "daily":
        if args.out is None:
            ap.error("daily needs --out")
        daily(args.out)
    else:
        {"backtest": backtest, "score": score}[args.stage]()


if __name__ == "__main__":
    main()
