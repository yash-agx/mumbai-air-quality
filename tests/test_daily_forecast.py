"""The forecast the app shows: same code as the scored test, and no guessing."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, _load


@pytest.fixture(scope="module")
def fc(script_module):
    return script_module("17_forecast.py", "forecast_daily_fc")


@pytest.fixture(scope="module")
def daily(script_module):
    return script_module("19_daily_forecast.py", "daily")


@pytest.fixture(scope="module")
def feed():
    return _load("aq_forecast_feed", "data/forecast_feed.py")


@pytest.fixture(scope="module")
def world(fc):
    """The committed test-period data and model."""
    readings = pd.read_parquet(fc.EXTENSION)
    return (readings, pd.read_parquet(fc.WEATHER),
            json.loads(fc.MODEL.read_text(encoding="utf-8")))


def ist(text):
    return pd.Timestamp(text, tz="Asia/Kolkata").tz_convert("UTC")


@pytest.mark.parametrize("now,target", [
    ("2026-12-17 19:17", "2026-12-18"),    # on time
    ("2026-12-18 02:00", "2026-12-18"),    # started hours late
    ("2026-12-18 18:59", "2026-12-18"),
    ("2026-12-18 19:00", "2026-12-19"),
])
def test_a_late_run_keeps_its_target(daily, now, target):
    day, newest = daily.schedule(ist(now), 72)
    assert day == pd.Timestamp(target)
    assert newest == ist(f"{target} 17:30") - pd.Timedelta(days=4)


def test_daily_forecast_matches_the_scored_one(daily, fc, world):
    readings, weather, fitted = world
    scored = pd.read_csv(ROOT / "reports" / "forecast_daily.csv", parse_dates=["day"])
    scored = scored[(scored["version"] == "B") & (scored["day"] >= "2026-09-10")]
    for row in scored.iloc[::12].itertuples():
        target, newest = daily.schedule(
            ist(f"{row.day - pd.Timedelta(days=1):%Y-%m-%d} 19:17"), 72)
        assert target == row.day
        got = daily.make_forecast(fc, readings, weather, fitted, target, newest)
        assert got["value"] == pytest.approx(row.model, abs=0.06)
        assert got["low"] == pytest.approx(row.low, abs=0.06)


def test_outage_gives_no_number(daily, fc, world):
    readings, weather, fitted = world
    target, newest = daily.schedule(ist("2026-11-19 19:17"), 72)
    few = readings[readings["station_id"].isin(readings["station_id"].unique()[:5])]
    got = daily.make_forecast(fc, few, weather, fitted, target, newest)
    assert got["status"] == "unavailable" and "value" not in got


def test_a_network_outage_is_named(daily, fc, world):
    """13-14 December 2026: every monitor silent for 11 hours."""
    readings, weather, fitted = world
    target, newest = daily.schedule(ist("2026-12-17 21:53"), 72)
    got = daily.make_forecast(fc, readings, weather, fitted, target, newest)
    assert got["status"] == "unavailable" and got["monitors"] == 0
    assert "silent for 11 of the 48 hours" in got["reason"]


def test_a_logged_forecast_is_never_rewritten(daily, tmp_path):
    first = {"target_day": "2026-12-18", "status": "ok", "value": 60.0}
    assert daily.save(tmp_path, first)
    assert not daily.save(tmp_path, {**first, "value": 99.0})
    assert pd.read_csv(tmp_path / "forecast_log.csv")["value"].tolist() == [60.0]
    assert json.loads((tmp_path / "forecast_latest.json").read_text())["value"] == 60.0


def test_a_failed_day_can_be_retried(daily, tmp_path):
    daily.save(tmp_path, {"target_day": "2026-12-18", "status": "unavailable"})
    assert daily.save(tmp_path, {"target_day": "2026-12-18", "status": "ok", "value": 60.0})


GOOD = {"target_day": "2026-12-18", "status": "ok", "value": 60, "low": 45, "high": 80,
        "readings_to": "2026-12-14T12:00:00+00:00"}


@pytest.mark.parametrize("now,label", [("2026-12-17 20:00", "Tomorrow"),
                                       ("2026-12-18 09:00", "Today")])
def test_label_follows_the_clock(feed, now, label):
    assert feed.current(GOOD, ist(now))["label"] == label


@pytest.mark.parametrize("payload,now", [
    (GOOD, "2026-12-19 00:01"), (None, "2026-12-17 20:00"), ({}, "2026-12-17 20:00"),
    ({**GOOD, "value": None}, "2026-12-17 20:00"),
    ({**GOOD, "value": float("nan")}, "2026-12-17 20:00"),
    ({**GOOD, "value": False}, "2026-12-17 20:00"),
    ({**GOOD, "value": "60"}, "2026-12-17 20:00"),
    ({**GOOD, "low": -1}, "2026-12-17 20:00"),
    ({**GOOD, "low": 80, "high": 40}, "2026-12-17 20:00"),
    ({**GOOD, "high": 10 ** 310}, "2026-12-17 20:00"),
    ({**GOOD, "readings_to": None}, "2026-12-17 20:00"),
    ({**GOOD, "target_day": None}, "2026-12-17 20:00"),
    ({"target_day": "2026-12-18", "status": "unavailable"}, "2026-12-17 20:00")])
def test_old_or_broken_forecasts_are_hidden(feed, payload, now):
    assert feed.current(payload, ist(now)) is None


def test_no_readings_at_all_gives_no_number(daily, fc, world):
    readings, weather, fitted = world
    target, newest = daily.schedule(ist("2026-11-19 19:17"), 72)
    got = daily.make_forecast(fc, readings.iloc[:0], weather, fitted, target, newest)
    assert got["status"] == "unavailable"


class Response:
    def __init__(self, status):
        self.status_code = status


@pytest.mark.parametrize("status,skipped", [(404, True), (403, False), (500, False)])
def test_only_a_delisted_monitor_is_skipped(monkeypatch, status, skipped):
    """An error that could hide real readings must stop the run."""
    import requests
    inp = _load("aq_inputs_for_daily", "data/fetch_forecast_inputs.py")
    fetch = inp.load_module("aq_fetch_for_daily", "data/fetch.py")
    monkeypatch.setattr(fetch, "get_key", lambda: "x")

    def api_get(path, key, **params):
        if path.startswith("locations/2/"):
            raise requests.exceptions.HTTPError("no", response=Response(status))
        return {"results": [{"id": 1, "parameter": {"name": "pm25"},
                             "datetimeLast": {"utc": "2026-12-14T00:00:00Z"}}]}
    monkeypatch.setattr(fetch, "api_get", api_get)
    monkeypatch.setattr(fetch, "fetch_sensor", lambda *a: [
        {"timestamp": "2026-12-13T00:30:00Z", "value": 50.0, "flagged": False}])
    monkeypatch.setattr(inp, "load_module", lambda *a: fetch)
    stations = pd.DataFrame({"station_id": [1, 2], "station_name": ["a", "b"],
                             "lat": 19.0, "lon": 72.9})
    start = pd.Timestamp("2026-12-12", tz="UTC").to_pydatetime()
    if skipped:
        assert inp.fetch_pm25(stations, start, start, skip_gone=True)["station_id"].tolist() == [1]
    else:
        with pytest.raises(SystemExit):
            inp.fetch_pm25(stations, start, start, skip_gone=True)
