"""Forecast tomorrow's citywide PM2.5 (reports/preregistration_forecast.md).

    python scripts/17_forecast.py train    choose the penalty, fit, save
    python scripts/17_forecast.py test     score the saved model, once

`train` never opens the test months' PM2.5. `test` refuses to run without a saved
model, and refuses to run twice unless --rerun gives a reason, which is
written into the report.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
SHIPPED = PROCESSED / "pm25_clean.parquet"
EXTENSION = PROCESSED / "pm25_extension.parquet"
WEATHER = PROCESSED / "weather_forecast.parquet"
HOURLY_2024 = ROOT / "data" / "interim" / "pm25_2024_hourly.parquet"
MODEL = PROCESSED / "forecast_model.json"
REPORT = ROOT / "reports" / "forecast.md"
DAILY = ROOT / "reports" / "forecast_daily.csv"

IST = "Asia/Kolkata"
TRAIN_END = pd.Timestamp("2026-08-26")
TEST_START, TEST_END = pd.Timestamp("2026-09-01"), pd.Timestamp("2026-12-14")

DELAY_H = {"A": 0, "B": 72}
# Stamps fall on :30 IST and clean.py floors them by up to 30 minutes, so the
# hour stamped 17:30 can run to 19:00, which is the issue time.
LAST_INPUT_HOUR = 17
MIN_HOURS_24, MIN_HOURS_6, MIN_STATIONS = 18, 4, 10

PM = ["log_m24", "trend_6h", "trend_prev"]
SEASON = ["sin_doy", "cos_doy"]
WX = ["wind", "u", "v", "temp", "rh", "log_rain"]
FEATURES = {"model": PM + SEASON + WX, "no_weather": PM + SEASON}

ALPHAS = np.logspace(-2, 3, 11)
N_FOLDS = 5
SEED, BLOCK, N_BOOT = 0, 7, 2000
MIN_GAIN, MIN_TEST_DAYS = 0.05, 60


# ---------------------------------------------------------------- data

def hourly_panel(df):
    """Hours x monitors, with every hour present so windows count real gaps."""
    w = df.pivot(index="timestamp", columns="station_id", values="value")
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="h"))


def read_panel(*paths):
    cols = ["station_id", "timestamp", "value"]
    return hourly_panel(pd.concat([pd.read_parquet(p)[cols] for p in paths]))


def city_window(wide, hours, min_hours):
    """Citywide mean of the `hours` ending at each stamp, NaN if thin."""
    r = wide.rolling(hours, min_periods=min_hours).mean()
    # min_periods counts readings, but a window running off the start of the
    # record would pass on a short stub.
    r.iloc[:hours - 1] = np.nan
    return r.mean(axis=1).where(r.notna().sum(axis=1) >= MIN_STATIONS)


def daily_weather(weather):
    """Forecast weather averaged over each IST day; incomplete days dropped."""
    w = weather.copy()
    rad = np.deg2rad(w["wind_direction_10m"])
    # Meteorological direction is where the wind comes FROM.
    w["u"] = -w["wind_speed_10m"] * np.sin(rad)
    w["v"] = -w["wind_speed_10m"] * np.cos(rad)
    w["day"] = w["time"].dt.tz_convert(IST).dt.tz_localize(None).dt.normalize()
    cols = {"wind_speed_10m": "wind", "u": "u", "v": "v",
            "temperature_2m": "temp", "relative_humidity_2m": "rh"}
    g = w.groupby("day")
    out = g[list(cols)].mean().rename(columns=cols)
    out["log_rain"] = np.log1p(g["precipitation"].sum(min_count=MIN_HOURS_24))
    complete = g[[*cols, "precipitation"]].count().min(axis=1) >= MIN_HOURS_24
    return out[complete]


def build_table(wide, weather, delay_h):
    """One row per target day: inputs known at issue time, and the target."""
    m24 = city_window(wide, 24, MIN_HOURS_24)
    m6 = city_window(wide, 6, MIN_HOURS_6)

    local = wide.index.tz_convert(IST)
    # The 24 h ending at the 23:30 stamp is exactly one IST calendar day.
    day_end = local.hour == 23
    target = pd.Series(m24[day_end].to_numpy(),
                       index=local[day_end].tz_localize(None).normalize())

    issue = wide.index[local.hour == LAST_INPUT_HOUR]
    newest = issue - pd.Timedelta(hours=delay_h)
    base = m24.reindex(newest).to_numpy()
    t = pd.DataFrame({
        "latest": base,
        "log_m24": np.log(base),
        "trend_6h": np.log(m6.reindex(newest).to_numpy() / base),
        "trend_prev": np.log(
            m24.reindex(newest - pd.Timedelta(hours=24)).to_numpy() / base),
    }, index=issue.tz_convert(IST).tz_localize(None).normalize()
        + pd.Timedelta(days=1))
    angle = 2 * np.pi * t.index.day_of_year.to_numpy() / 365.25
    t["sin_doy"], t["cos_doy"] = np.sin(angle), np.cos(angle)
    t["target"] = target.reindex(t.index)
    if weather is not None:
        t = t.join(daily_weather(weather))
    return t.rename_axis("day").dropna()


# ---------------------------------------------------------------- model

def fit_ridge(table, features, alpha):
    X = table[features].to_numpy()
    y = np.log(table["target"] / table["latest"]).to_numpy()
    mean, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mean) / sd
    coef = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]),
                           Z.T @ (y - y.mean()))
    return {"features": list(features), "alpha": float(alpha),
            "mean": mean.tolist(), "sd": sd.tolist(),
            "coef": coef.tolist(), "intercept": float(y.mean())}


def predict(m, table):
    Z = (table[m["features"]].to_numpy() - m["mean"]) / np.array(m["sd"])
    return table["latest"].to_numpy() * np.exp(m["intercept"] + Z @ m["coef"])


def folds(n):
    """Expanding windows: always fit on the past, predict the next block."""
    edges = np.linspace(0, n, N_FOLDS + 2).astype(int)
    return [(np.arange(a), np.arange(a, b)) for a, b in zip(edges[1:-1], edges[2:])]


def choose_alpha(table, features):
    """(penalty with the lowest fold MAE, its out-of-fold predictions)."""
    best = None
    for alpha in ALPHAS:
        parts = [pd.Series(predict(fit_ridge(table.iloc[tr], features, alpha),
                                   table.iloc[te]), index=table.index[te])
                 for tr, te in folds(len(table))]
        oof = pd.concat(parts)
        mae = (oof - table.loc[oof.index, "target"]).abs().mean()
        if best is None or mae < best[0]:
            best = (mae, alpha, oof)
    return best[1], best[2]


def fit_version(table):
    out = {}
    for name, features in FEATURES.items():
        alpha, oof = choose_alpha(table, features)
        m = fit_ridge(table, features, alpha)
        truth = table.loc[oof.index]
        ratio = np.log(truth["target"] / oof)
        m["range80"] = np.quantile(ratio, [0.1, 0.9]).tolist()
        m["cv_mae"] = float((oof - truth["target"]).abs().mean())
        m["cv_mae_persistence"] = float(
            (truth["latest"] - truth["target"]).abs().mean())
        out[name] = m
    out["n_train"] = len(table)
    return out


# ---------------------------------------------------------------- scoring

def block_bootstrap(diff, seed=SEED):
    """95% interval for a mean, resampling 7-day runs (circular)."""
    diff = np.asarray(diff, float)
    n, rng = len(diff), np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(N_BOOT, int(np.ceil(n / BLOCK))))
    idx = (starts[:, :, None] + np.arange(BLOCK)) % n
    means = diff[idx.reshape(N_BOOT, -1)[:, :n]].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def score(table, fitted):
    pred = pd.DataFrame({"target": table["target"],
                         "persistence": table["latest"]})
    for name in FEATURES:
        pred[name] = predict(fitted[name], table)
    err = pred.drop(columns="target").sub(pred["target"], axis=0)
    mae = err.abs().mean()
    res = {"n": len(pred), "mae": mae.to_dict(), "bias": err.mean().to_dict()}
    for base in ("persistence", "no_weather"):
        lo, hi = block_bootstrap(err["model"].abs() - err[base].abs())
        res[f"vs_{base}"] = {"gain": float(1 - mae["model"] / mae[base]),
                             "diff": float(mae["model"] - mae[base]),
                             "ci": [float(lo), float(hi)]}
    lo, hi = np.exp(fitted["model"]["range80"])
    pred["low"], pred["high"] = pred["model"] * lo, pred["model"] * hi
    res["coverage80"] = float(pred["target"].between(pred["low"], pred["high"]).mean())
    v = res["vs_persistence"]
    res["verdict"] = ("too thin" if len(pred) < MIN_TEST_DAYS else
                      "pass" if v["gain"] >= MIN_GAIN and v["ci"][1] < 0 else "fail")
    return res, pred


def reading(a, b):
    if "too thin" in (a, b):
        return "Too few test days for a verdict."
    return {("pass", "pass"): "Forecastable, including on delayed data.",
            ("pass", "fail"): "Forecastable in principle, but not on this "
                              "project's delayed feed.",
            ("fail", "pass"): "Mixed: only the delayed version passed.",
            ("fail", "fail"): "No useful skill over persistence (null)."}[(a, b)]


def write_report(results, preds, note):
    L = ["# Can tomorrow's citywide PM2.5 be forecast?", "",
         "Rules fixed in advance in `preregistration_forecast.md`.", "",
         f"**Reading:** {reading(results['A']['verdict'], results['B']['verdict'])}", ""]
    if note:
        L += [f"**Second run.** Reason: {note}", ""]
    L += ["| version | method | days | MAE (µg/m³) | bias (µg/m³) |", "|---|---|---:|---:|---:|"]
    for k, r in results.items():
        for m in r["mae"]:
            L.append(f"| {k} | {m} | {r['n']} | {r['mae'][m]:.2f} | {r['bias'][m]:+.2f} |")
    L += ["", "| version | against | MAE change | 95% interval | MAE lower by | verdict |",
          "|---|---|---:|---|---:|---|"]
    for k, r in results.items():
        for base in ("persistence", "no_weather"):
            v = r[f"vs_{base}"]
            verdict = r["verdict"] if base == "persistence" else "secondary"
            L.append(f"| {k} | {base} | {v['diff']:+.2f} | {v['ci'][0]:+.2f} to "
                     f"{v['ci'][1]:+.2f} | {100 * v['gain']:.1f}% | {verdict} |")
    L += [""] + [f"80% range covered {100 * r['coverage80']:.0f}% of days (version {k})."
                 for k, r in results.items()]
    L += ["", "## By month (descriptive only)", "",
          "| version | month | days | persistence MAE | model MAE |", "|---|---|---:|---:|---:|"]
    for k, p in preds.items():
        for month, g in p.groupby(p.index.strftime("%Y-%m")):
            e = g.sub(g["target"], axis=0).abs().mean()
            L.append(f"| {k} | {month} | {len(g)} | {e['persistence']:.2f} | {e['model']:.2f} |")
    L += ["", "Weather forecasts: Open-Meteo.com, CC BY 4.0. PM2.5: CPCB via OpenAQ.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- stages

def need(*paths):
    for p in paths:
        if not p.exists():
            sys.exit(f"{p.relative_to(ROOT)} not found. Run "
                     "data/fetch_forecast_inputs.py, then the train stage.")


def train():
    need(HOURLY_2024, SHIPPED, WEATHER)
    if REPORT.exists():
        sys.exit("The test has been scored, so the model is frozen.")
    wide = read_panel(HOURLY_2024, SHIPPED)
    weather = pd.read_parquet(WEATHER)
    fitted = {}
    for k, delay in DELAY_H.items():
        table = build_table(wide, weather, delay).loc[:TRAIN_END]
        fitted[k] = fit_version(table)
        by_year = table.groupby(table.index.year).size().to_dict()
        print(f"Version {k}: {len(table)} training days {by_year}")
        print(f"  persistence   fold MAE {fitted[k]['model']['cv_mae_persistence']:.2f}")
        for name in FEATURES:
            m = fitted[k][name]
            print(f"  {name:<12}  fold MAE {m['cv_mae']:.2f}   penalty {m['alpha']:g}")
    MODEL.write_text(json.dumps(fitted, indent=1), encoding="utf-8")
    print(f"Saved {MODEL.relative_to(ROOT)}. Commit it before running test.")


def test(note):
    need(SHIPPED, EXTENSION, WEATHER, MODEL)
    if REPORT.exists() and not note:
        sys.exit("Already scored once. A second run needs --rerun \"reason\".")
    fitted = json.loads(MODEL.read_text(encoding="utf-8"))
    wide = read_panel(SHIPPED, EXTENSION)
    weather = pd.read_parquet(WEATHER)
    tables = {k: build_table(wide, weather, d).loc[TEST_START:TEST_END]
              for k, d in DELAY_H.items()}
    results, preds = {}, {}
    for k, table in tables.items():
        if table.empty:
            sys.exit(f"Version {k} has no test days to score.")
        results[k], preds[k] = score(table, fitted[k])
    if note:
        old = REPORT.with_name("forecast_first_run.md")
        if not old.exists():
            REPORT.rename(old)
    write_report(results, preds, note)
    pd.concat(preds, names=["version"]).round(2).to_csv(DAILY)
    print(REPORT.read_text(encoding="utf-8"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "test"])
    ap.add_argument("--rerun", metavar="REASON")
    args = ap.parse_args()
    train() if args.stage == "train" else test(args.rerun)


if __name__ == "__main__":
    main()
