import numpy as np
import pandas as pd


def features(readings, weather, target_day):
    day = pd.Timestamp(target_day).tz_localize("Asia/Kolkata")
    end = day - pd.Timedelta(days=4) + pd.Timedelta(hours=17, minutes=30)
    # Use the newest complete city mean, or the median of older usable days.
    pm = None
    if not readings.empty:
        age = (end - readings.timestamp).dt.days
        stats = readings.groupby([age, "station_id"]).value.agg(["count", "mean"])
        valid = stats["mean"][stats["count"] >= 18]
        daily = valid.groupby(level=0).agg(["count", "mean"])
        good = daily["mean"][daily["count"] >= 10].reindex(range(10)).dropna()
        if len(good):
            pm = float(good.get(0, good.median()))

    if weather.empty:
        return pm, None
    # Use the issue date and target date in local time.
    lag = (day + pd.Timedelta(hours=23, minutes=59) - weather.time).dt.days
    w = weather[lag.isin([0, 1])].sort_values("time")
    angle = np.radians(w.wind_direction_10m)
    data = pd.DataFrame(dict(speed=np.log1p(w.wind_speed_10m),
                             north=np.cos(angle), east=np.sin(angle),
                             rain=np.log1p(w.precipitation),
                             temp=w.temperature_2m, humidity=w.relative_humidity_2m))
    groups = data.groupby(w.time.dt.tz_convert("Asia/Kolkata").dt.date)
    met = groups.mean()
    met["swing"] = groups.temp.max() - groups.temp.min()
    complete = met[groups.count().min(axis=1) >= 18]
    if complete.empty:
        return pm, None
    return pm, complete.mean().to_numpy()


def estimate(pm, x, params):
    if x is None:
        return pm
    # Nearby days get larger weights. Set the distance scale by neighbour 15.
    diff = (np.asarray(params["weather"]) - x) / params["scale"]
    dist = (diff ** 2).sum(axis=1)
    radius = max(np.partition(dist, 14)[14], 1e-6)
    weights = np.exp(-2 * dist / radius)
    # Fit log PM against weather differences. At zero difference use the intercept.
    design = np.column_stack((np.ones(len(dist)), diff))
    weighted = design.T * weights
    penalty = np.diag([0.] + [params["ridge"]] * len(x))
    y = np.asarray(params["log_pm"])
    beta = np.linalg.solve(weighted @ design + penalty, weighted @ y)
    centre = np.average(y, weights=weights)
    value = np.exp(np.clip(beta[0], centre - 0.3, centre + 0.3))
    if pm is not None:
        clean = np.clip((25 - pm) / 10, 0, 0.8)
        west = np.clip((-x[2] - 0.2) * 2, 0, 1)
        value += clean * west * (pm - value)
    return float(value)


def forecast(readings, weather, target_day, params):
    pm, x = features(readings, weather, target_day)
    value = estimate(pm, x, params)
    if value is None or not 0 < value < 999:
        return None
    factor = params["factor"] if x is not None else params["fallback_factor"]
    return dict(value=float(value), low=float(value / factor),
                high=float(min(999., value * factor)))
