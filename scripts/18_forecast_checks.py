"""Robustness checks on the forecast result, added after it was scored.

    python scripts/18_forecast_checks.py

A code review of scripts/17_forecast.py raised four points. None of this was
pre-registered, so all of it is exploratory: the scored result in
reports/forecast.md stands as it is, and the frozen model is not changed.

  1  Blocks of seven scored days can span more than seven calendar days,
     because days without data are dropped first. Redone on the calendar.
  2  Versions A and B are scored on different days. Redone on shared days.
  3  In the training folds, the last target day was not over when the first
     prediction after it was issued. The penalty is re-chosen with those days
     removed, and the refitted model is compared with the frozen one.
  4  A zero citywide mean would give an infinite input. Checked for.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "forecast_checks.md"


def load_forecast():
    spec = importlib.util.spec_from_file_location(
        "forecast", ROOT / "scripts" / "17_forecast.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def calendar_bootstrap(diff, start, end, block, n_boot=2000, seed=0):
    """Block bootstrap over calendar days; days without a score stay as gaps."""
    x = diff.reindex(pd.date_range(start, end)).to_numpy()
    n, rng = len(x), np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    return np.nanquantile(np.nanmean(x[idx], axis=1), [0.025, 0.975])


def purged_alpha(fc, table, features, gap_days):
    """choose_alpha, keeping only targets that were complete and available."""
    best = None
    for alpha in fc.ALPHAS:
        parts = []
        for tr, te in fc.folds(len(table)):
            known = table.index[tr] < table.index[te][0] - pd.Timedelta(days=gap_days)
            m = fc.fit_ridge(table.iloc[tr[known]], features, alpha)
            parts.append(pd.Series(fc.predict(m, table.iloc[te]),
                                   index=table.index[te]))
        oof = pd.concat(parts)
        mae = (oof - table.loc[oof.index, "target"]).abs().mean()
        if best is None or mae < best[0]:
            best = (mae, alpha)
    return best[1]


def compare(pred, model="model"):
    """(persistence MAE, model MAE, daily difference)."""
    m = (pred[model] - pred["target"]).abs()
    b = (pred["persistence"] - pred["target"]).abs()
    return b.mean(), m.mean(), m - b


def main():
    fc = load_forecast()
    fitted = json.loads(fc.MODEL.read_text(encoding="utf-8"))
    weather = pd.read_parquet(fc.WEATHER)
    test_wide = fc.read_panel(fc.SHIPPED, fc.EXTENSION)
    train_wide = fc.read_panel(fc.HOURLY_2024, fc.SHIPPED)
    span = (fc.TEST_START, fc.TEST_END)

    tables = {k: fc.build_table(test_wide, weather, d).loc[slice(*span)]
              for k, d in fc.DELAY_H.items()}
    preds = {k: fc.score(tables[k], fitted[k])[1] for k in tables}
    shared = preds["A"].index.intersection(preds["B"].index)

    rows = []
    def add(version, check, pred, block=7, model="model"):
        base, mae, diff = compare(pred, model)
        lo, hi = calendar_bootstrap(diff, *span, block)
        rows.append(f"| {version} | {check} | {len(pred)} | {base:.2f} | {mae:.2f} | "
                    f"{100 * (1 - mae / base):.1f}% | {lo:+.2f} to {hi:+.2f} |")

    notes = []
    for k, delay in fc.DELAY_H.items():
        for block in (7, 14, 21):
            add(k, f"{block}-day calendar blocks", preds[k], block)
        add(k, "days shared by A and B", preds[k].loc[shared])

        train = fc.build_table(train_wide, weather, delay).loc[:fc.TRAIN_END]
        alpha = purged_alpha(fc, train, fc.FEATURES["model"], 1 + delay // 24)
        refit = fc.fit_ridge(train, fc.FEATURES["model"], alpha)
        p = preds[k].assign(purged=fc.predict(refit, tables[k]))
        add(k, "penalty re-chosen without the fold-edge days", p, model="purged")
        notes.append(f"- Version {k}: penalty {fitted[k]['model']['alpha']:g} frozen, "
                     f"{alpha:g} re-chosen.")
        bad = int(np.isinf(tables[k].to_numpy(float)).sum()
                  + np.isinf(train.to_numpy(float)).sum())
        notes.append(f"- Version {k}: {bad} infinite inputs in training or test.")

    text = "\n".join([
        "# Robustness checks on the forecast (exploratory)", "",
        "Added after scoring, following a code review. The result in "
        "[`forecast.md`](forecast.md) is unchanged.", "",
        "| version | check | days | persistence MAE | model MAE | MAE lower by | 95% interval |",
        "|---|---|---:|---:|---:|---:|---|", *rows, "", *notes, ""])
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
