"""Run python submission/train_second_model.py from the pack."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from second_model import features, estimate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contest_inputs import inputs_for


def fit(rows):
    # Store examples for local regression. No random sampling.
    usable = [(x.tolist(), np.log(y)) for d, pm, x, y in rows if x is not None]
    weather, log_pm = zip(*usable)
    return dict(weather=weather, log_pm=log_pm, ridge=3.,
                scale=[0.35, 0.6, 0.6, 0.4, 4., 22., 3.])


def train(rows):
    params = fit(rows)
    # Collect errors on earlier, unseen months with four full days held out.
    errors = []
    for start in sorted({d.replace(day=1) for d, _, _, _ in rows}):
        past = [row for row in rows if row[0] < start - pd.Timedelta(days=4)]
        if len(past) < 50:
            continue
        model = fit(past)
        for d, pm, x, y in rows:
            if d.replace(day=1) == start and x is not None:
                errors.append(abs(np.log(y / estimate(pm, x, model))))
    params["factor"] = float(np.exp(np.quantile(errors, 0.8)))
    gaps = [abs(np.log(y / pm)) for d, pm, x, y in rows if pm is not None]
    params["fallback_factor"] = float(np.exp(np.quantile(gaps, 0.8)))
    return params


def examples():
    data = HERE.parent / "data"
    r = pd.read_csv(data / "readings.csv.gz", parse_dates=["timestamp"])
    w = pd.read_csv(data / "weather.csv.gz", parse_dates=["time"])
    targets = pd.read_csv(data / "targets.csv", parse_dates=["day"])
    for d, y in targets[["day", "target"]].dropna().itertuples(index=False, name=None):
        pm, x = features(*inputs_for(r, w, d), d)
        yield d, pm, x, y


if __name__ == "__main__":
    np.random.seed(42)
    params = train(list(examples()))
    (HERE / "second_model.json").write_text(json.dumps(params, allow_nan=False), encoding="utf8")
