"""scripts/17_forecast.py: no peeking, honest windows, and a fair score."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def fc(script_module):
    return script_module("17_forecast.py", "forecast")


@pytest.fixture(scope="module")
def inputs_mod():
    from conftest import _load
    return _load("aq_forecast_inputs", "data/fetch_forecast_inputs.py")


def make_world(days=200, stations=12, seed=0, wind_effect=0.0):
    """A citywide level that wanders, optionally pushed down by windy days."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-03-01", tz="Asia/Kolkata") + pd.Timedelta(minutes=30)
    hours = pd.date_range(start, periods=24 * days, freq="h").tz_convert("UTC")
    wind = np.repeat(rng.uniform(1, 6, days), 24)
    ar = np.zeros(days)
    for i in range(1, days):
        ar[i] = 0.7 * ar[i - 1] + rng.normal(0, 0.15)
    level = np.exp(3.5 + np.repeat(ar, 24) - wind_effect * (wind - 3.5))
    wide = pd.DataFrame(level[:, None] * np.exp(rng.normal(0, 0.05, (len(hours), stations))),
                        index=hours, columns=range(stations))
    weather = pd.DataFrame({"time": hours, "temperature_2m": 28.0,
                            "relative_humidity_2m": 70.0, "precipitation": 0.0,
                            "wind_speed_10m": wind, "wind_direction_10m": 270.0})
    return wide, weather


@pytest.mark.parametrize("version", ["A", "B"])
def test_nothing_after_the_cutoff_reaches_the_inputs(fc, version):
    wide, weather = make_world(60)
    delay = fc.DELAY_H[version]
    day = pd.Timestamp("2025-04-10")
    before = fc.build_table(wide, weather, delay).loc[day]
    cutoff = (pd.Timestamp("2025-04-09 18:30", tz="Asia/Kolkata")
              - pd.Timedelta(hours=delay))
    changed = wide.copy()
    changed.loc[changed.index >= cutoff] *= 10
    after = fc.build_table(changed, weather, delay).loc[day]
    inputs = ["latest", *fc.FEATURES["model"]]
    pd.testing.assert_series_equal(before[inputs], after[inputs])
    assert after["target"] == pytest.approx(10 * before["target"])


def test_the_hour_just_before_the_cutoff_is_used(fc):
    wide, weather = make_world(60)
    day = pd.Timestamp("2025-04-10")
    changed = wide.copy()
    changed.loc[pd.Timestamp("2025-04-09 17:30", tz="Asia/Kolkata")] *= 10
    assert (fc.build_table(changed, weather, 0).loc[day, "latest"]
            > fc.build_table(wide, weather, 0).loc[day, "latest"])


def test_target_is_the_ist_calendar_day(fc):
    wide, weather = make_world(40)
    day = pd.Timestamp("2025-03-20")
    local = wide.index.tz_convert("Asia/Kolkata").tz_localize(None)
    expected = wide[local.normalize() == day].mean().mean()
    assert fc.build_table(wide, weather, 0).loc[day, "target"] == pytest.approx(expected)


def test_thin_hours_and_thin_networks_are_rejected(fc):
    wide, _ = make_world(3, stations=10)
    assert fc.city_window(wide, 24, 18).notna().sum() == len(wide) - 23
    gap = wide.copy()
    gap.iloc[24:31, 0] = np.nan           # one monitor left with 17 of 24 hours
    assert np.isnan(fc.city_window(gap, 24, 18).iloc[47])


def test_a_gap_in_the_record_is_not_bridged(fc):
    """2024 ends in December and the main record starts in March 2025."""
    wide, weather = make_world(60)
    gappy = fc.hourly_panel(wide.drop(wide.index[480:960]).melt(
        ignore_index=False, var_name="station_id").rename_axis("timestamp")
        .reset_index())
    full = fc.build_table(wide, weather, 0)
    cut = fc.build_table(gappy, weather, 0)
    local = wide.index[480:960].tz_convert("Asia/Kolkata").tz_localize(None)
    lost = full.index.difference(cut.index)
    assert set(local.normalize().unique()) <= set(lost)
    assert len(lost) <= 23                 # the 20 missing days and the re-entry
    # The first day back may use a window with 18 to 23 of its 24 hours, which
    # the coverage rule allows; every other day must be untouched by the gap.
    back = cut.index[cut.index > local[-1]][0]
    same = cut.index.drop(back)
    pd.testing.assert_frame_equal(cut.loc[same], full.loc[same])


def test_wind_from_the_west_blows_east(fc):
    _, weather = make_world(3)
    d = fc.daily_weather(weather)
    assert np.allclose(d["u"], d["wind"]) and np.allclose(d["v"], 0, atol=1e-9)


def test_folds_only_look_backwards(fc):
    for tr, te in fc.folds(200):
        assert tr.max() < te.min()


def test_heavy_penalty_leaves_persistence_times_a_constant(fc):
    t = fc.build_table(*make_world(120), 0)
    p = fc.predict(fc.fit_ridge(t, fc.FEATURES["model"], 1e12), t)
    ratio = p / t["latest"]
    assert ratio.max() - ratio.min() < 1e-6


def test_a_real_weather_effect_is_found(fc):
    t = fc.build_table(*make_world(400, wind_effect=0.2), 0)
    res, _ = fc.score(t.iloc[300:], fc.fit_version(t.iloc[:300]))
    assert res["verdict"] == "pass"
    assert res["vs_no_weather"]["ci"][1] < 0


def test_unforecastable_world_does_not_pass(fc):
    """Random walk in log PM2.5: persistence is already the best forecast."""
    wide, weather = make_world(400)
    rng = np.random.default_rng(3)
    walk = np.exp(3.5 + np.cumsum(rng.normal(0, 0.02, len(wide))))
    wide = wide * 0 + walk[:, None]
    t = fc.build_table(wide, weather, 0)
    res, _ = fc.score(t.iloc[300:], fc.fit_version(t.iloc[:300]))
    assert res["verdict"] == "fail"


def test_few_days_give_no_verdict(fc):
    t = fc.build_table(*make_world(200, wind_effect=0.2), 0)
    res, _ = fc.score(t.iloc[-30:], fc.fit_version(t.iloc[:150]))
    assert res["verdict"] == "too thin"


def test_train_and_test_periods_do_not_touch(fc):
    assert fc.TRAIN_END < fc.TEST_START


def test_weather_parser_reads_only_the_48h_series(inputs_mod):
    hourly = {"time": ["2026-01-01T00:00", "2026-01-01T01:00"]}
    for v in inputs_mod.WEATHER_VARS:
        hourly[v] = [99, 99]
        hourly[v + "_previous_day2"] = [1.5, None]
    w = inputs_mod.parse_weather({"hourly": hourly})
    assert w.loc[0, "temperature_2m"] == 1.5 and w["precipitation"].isna().sum() == 1


def test_station_names_survive_the_round_trip(inputs_mod, clean_mod):
    shipped = pd.DataFrame({"station_id": [1], "lat": [19.0], "lon": [72.9],
                            "site": ["Kurla, Mumbai"], "agency": ["MPCB"]})
    name = inputs_mod.station_table(shipped)["station_name"].iloc[0]
    assert clean_mod.split_name(name) == ("Kurla, Mumbai", "MPCB")


@pytest.fixture(scope="module")
def checks(script_module):
    return script_module("18_forecast_checks.py", "forecast_checks")


def test_calendar_blocks_match_when_no_day_is_missing(fc, checks):
    days = pd.date_range("2026-09-01", periods=70)
    d = pd.Series(np.random.default_rng(0).normal(-1, 2, 70), index=days)
    assert np.allclose(checks.calendar_bootstrap(d, days[0], days[-1], 7),
                       fc.block_bootstrap(d))


def test_calendar_blocks_keep_gaps(checks):
    days = pd.date_range("2026-09-01", periods=70)
    d = pd.Series(-1.0, index=days.delete(range(20, 30)))
    assert np.allclose(checks.calendar_bootstrap(d, days[0], days[-1], 7), -1.0)


def test_purging_drops_targets_unknown_at_issue_time(fc, checks, monkeypatch):
    t = fc.build_table(*make_world(200), 0)
    seen, real = [], fc.fit_ridge
    monkeypatch.setattr(fc, "fit_ridge",
                        lambda tab, *a: seen.append(tab.index.max()) or real(tab, *a))
    checks.purged_alpha(fc, t, fc.FEATURES["model"], 4)
    firsts = [t.index[te][0] for _, te in fc.folds(len(t))]
    assert all(last < first - pd.Timedelta(days=4)
               for last, first in zip(seen, firsts))
