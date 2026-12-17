"""Score the live forecast log (reports/preregistration_live_forecast.md).

    python scripts/21_score_live.py

Refuses to run before the scoring date, and refuses to run twice.
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOG_URL = ("https://raw.githubusercontent.com/yash-agx/mumbai-air-quality/"
           "forecast-data/forecast_log.csv")
REPORT = ROOT / "reports" / "live_forecast.md"
DAILY = ROOT / "reports" / "live_forecast_daily.csv"

START, END = pd.Timestamp("2026-12-19"), pd.Timestamp("2027-03-31")
SCORE_FROM = pd.Timestamp("2027-04-07", tz="Asia/Kolkata")
MIN_GAIN, MIN_DAYS = 0.05, 60


def load_module(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sort_log(log):
    """(forecasts made in time, counts of every kind of day)."""
    log = log.assign(day=pd.to_datetime(log["target_day"]),
                     issued=pd.to_datetime(log["issued_at"], utc=True))
    log = log[log["day"].between(START, END)]
    ok = log[log["status"] == "ok"].drop_duplicates("day").set_index("day")
    in_time = ok["issued"] < ok.index.tz_localize("Asia/Kolkata")
    days = pd.date_range(START, END)
    counts = {"days in the period": len(days), "forecast in time": int(in_time.sum()),
              "forecast late": int((~in_time).sum()),
              "unavailable": len(set(log["day"]) - set(ok.index)),
              "no run": len(days.difference(log["day"]))}
    return ok.loc[in_time, ["value", "low", "high", "latest"]].astype(float), counts


def daily_actual(fc, wide):
    """Citywide mean per IST day, under the back-test's coverage rules."""
    m24 = fc.city_window(wide, 24, fc.MIN_HOURS_24)
    local = wide.index.tz_convert(fc.IST)
    end = local.hour == 23
    return pd.Series(m24[end].to_numpy(), name="actual",
                     index=local[end].tz_localize(None).normalize()).dropna()


def score(forecasts, actual, bootstrap):
    d = forecasts.join(actual, how="inner")
    if d.empty:
        return {"days": 0, "verdict": "no verdict (too few days)"}, d
    model = (d["value"] - d["actual"]).abs()
    base = (d["latest"] - d["actual"]).abs()
    lo, hi = bootstrap(model - base, START, END, 7)
    gain = 1 - model.mean() / base.mean()
    verdict = ("no verdict (too few days)" if len(d) < MIN_DAYS else
               "pass" if gain >= MIN_GAIN and hi < 0 else "fail")
    return {"days": len(d), "persistence": base.mean(), "model": model.mean(),
            "gain": gain, "lo": lo, "hi": hi, "verdict": verdict,
            "bias": (d["value"] - d["actual"]).mean(),
            "covered": d["actual"].between(d["low"], d["high"]).mean()}, d


def write_report(r, counts, d):
    L = ["# Does the forecast hold up on real days?", "",
         "Rules fixed in advance in `preregistration_live_forecast.md`.", "",
         f"**Result: {r['verdict']}**, on {r['days']} scored days.", ""]
    if r["days"]:
        L += ["| persistence MAE | model MAE | MAE lower by | difference, 95% interval |",
              "|---:|---:|---:|---|",
              f"| {r['persistence']:.2f} | {r['model']:.2f} | {100 * r['gain']:.1f}% | "
              f"{r['model'] - r['persistence']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] |", "",
              f"Bias {r['bias']:+.2f} µg/m³. The 80% range held the actual value on "
              f"{100 * r['covered']:.0f}% of days.", "",
              "| month | days | persistence MAE | model MAE |", "|---|---:|---:|---:|"]
        for month, g in d.groupby(d.index.strftime("%Y-%m")):
            L.append(f"| {month} | {len(g)} | {(g['latest'] - g['actual']).abs().mean():.2f} "
                     f"| {(g['value'] - g['actual']).abs().mean():.2f} |")
        L.append("")
    L += ["| kind of day | count |", "|---|---:|",
          *(f"| {k} | {v} |" for k, v in counts.items()), ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if pd.Timestamp.now(tz="UTC") < SCORE_FROM:
        sys.exit(f"The live log is scored on or after {SCORE_FROM:%d %B %Y}.")
    if REPORT.exists():
        sys.exit("Already scored.")
    fc = load_module("aq_forecast", "scripts/17_forecast.py")
    checks = load_module("aq_forecast_checks", "scripts/18_forecast_checks.py")
    inp = load_module("aq_forecast_inputs", "data/fetch_forecast_inputs.py")
    clean = load_module("aq_clean", "data/clean.py")

    forecasts, counts = sort_log(pd.read_csv(LOG_URL))
    stations = inp.station_table(pd.read_parquet(inp.SHIPPED))
    raw = inp.fetch_pm25(stations, (START - pd.Timedelta(days=2)).tz_localize("UTC").to_pydatetime(),
                         (END + pd.Timedelta(days=1)).tz_localize("UTC").to_pydatetime(),
                         skip_gone=True)
    actual = daily_actual(fc, fc.hourly_panel(clean.clean(raw)[0]))
    result, daily = score(forecasts, actual, checks.calendar_bootstrap)
    write_report(result, counts, daily)
    daily.round(2).to_csv(DAILY)
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
