"""The contest: equal inputs, one frozen second model, rules applied as written."""

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def by_path(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def contest(script_module):
    return script_module("23_contest.py", "contest")


@pytest.fixture(scope="module")
def inputs():
    return by_path("contest_inputs_t", "data/contest_inputs.py")


@pytest.fixture(scope="module")
def boot(script_module):
    return script_module("18_forecast_checks.py", "contest_checks").calendar_bootstrap


def test_both_models_stop_at_the_same_reading(inputs, script_module):
    issue = script_module("19_daily_forecast.py", "contest_daily")
    now = pd.Timestamp("2026-12-19 19:17", tz="Asia/Kolkata").tz_convert("UTC")
    target, newest = issue.schedule(now, 72)
    assert inputs.newest_reading(target) == newest
    assert newest == pd.Timestamp("2026-12-16 17:30", tz="Asia/Kolkata")


def test_inputs_hold_nothing_from_later(inputs):
    hours = pd.date_range("2026-11-01", "2026-12-31", freq="h", tz="UTC")
    r = pd.DataFrame({"station_id": 1, "timestamp": hours, "value": 1.0})
    w = pd.DataFrame({"time": hours, "temperature_2m": 1.0})
    got_r, got_w = inputs.inputs_for(r, w, "2026-12-20")
    assert got_r["timestamp"].max() == pd.Timestamp("2026-12-16 12:00", tz="UTC")
    assert len(got_r) == 15 * 24 == len(got_w)
    assert got_w["time"].max() == pd.Timestamp("2026-12-20 18:00", tz="UTC")


def test_pack_stops_before_the_test_months(script_module, inputs):
    fc = script_module("17_forecast.py", "contest_fc")
    readings, weather, targets, _ = script_module(
        "22_second_model_pack.py", "pack").build(fc, inputs)
    assert targets.index.max() == fc.TRAIN_END
    assert max(readings["timestamp"].max(), weather["time"].max()) < pd.Timestamp(
        "2026-08-27", tz="Asia/Kolkata")


def frames(miss_first, miss_second, n=90, base=9.0):
    days = pd.date_range("2026-12-20", periods=n)
    wobble = np.random.default_rng(0).normal(0, 0.4, n)
    one = pd.DataFrame({"value": 60 + miss_first + wobble, "low": 40.0, "high": 80.0,
                        "latest": 60 + base}, index=days)
    two = pd.DataFrame({"value": 60 + miss_second - wobble, "low": 40.0, "high": 80.0},
                       index=days)
    return one, two, pd.Series(60.0, index=days)


@pytest.mark.parametrize("first,second,winner,average,useful,lead", [
    (6, 3, "second model", "no clear gain", True, "second"),
    (3, 6, "first model", "no clear gain", True, "first"),
    (5, 5, "no clear winner", "no clear gain", True, "first"),
    (5, -5, "no clear winner", "helps", True, "average"),
    (12, 8.8, "second model", "no clear gain", False, "first"),
    (5, 8.8, "first model", "no clear gain", False, "first")])
def test_verdicts(contest, boot, first, second, winner, average, useful, lead):
    one, two, actual = frames(first, second)
    r, _ = contest.compare(one, two, actual, one.index[0], one.index[-1], boot)
    assert (r["winner"], r["average"], r["useful"]) == (winner, average, useful)
    assert contest.leader(r) == lead
    assert winner in contest.report("t", r, _, "first")


def test_only_shared_days_count_and_too_few_give_no_verdict(contest, boot):
    one, two, actual = frames(5, 3)
    r, d = contest.compare(one.iloc[:50], two, actual, one.index[0], one.index[-1], boot)
    assert (r["days"], r["extra"], r["useful"]) == (50, 40, False)
    assert "no verdict" in contest.report("t", r, d, "first")


def test_changed_model_is_refused(contest, monkeypatch, tmp_path):
    for name in ("second_model.py", "second_model.json"):
        (tmp_path / name).write_bytes(b"a\nb")
    monkeypatch.setattr(contest, "LOCK", tmp_path / "locked.json")
    print_ = contest.fingerprint(tmp_path)
    contest.LOCK.write_text(json.dumps({"sha256": print_, "useful": True}))
    monkeypatch.setattr(contest, "fingerprint", lambda: print_)
    assert contest.locked()["useful"]
    monkeypatch.undo()
    (tmp_path / "second_model.py").write_bytes(b"a\r\nb")
    assert contest.fingerprint(tmp_path) == print_
    (tmp_path / "second_model.py").write_bytes(b"a\nc")
    changed = contest.fingerprint(tmp_path)
    assert changed != print_
    monkeypatch.setattr(contest, "LOCK", tmp_path / "locked.json")
    monkeypatch.setattr(contest, "fingerprint", lambda: changed)
    with pytest.raises(SystemExit, match="not the version"):
        contest.locked()


def test_back_test_scores_the_first_model_as_published(contest, script_module):
    fc = script_module("17_forecast.py", "contest_fc2")
    got = contest.first_backtest(fc, fc.read_panel(fc.SHIPPED, fc.EXTENSION),
                                 pd.read_parquet(fc.WEATHER))
    old = pd.read_csv(ROOT / "reports" / "forecast_daily.csv", parse_dates=["day"])
    old = old[old["version"] == "B"].set_index("day")
    assert np.allclose(got.loc[old.index, "value"], old["model"], atol=0.006)


NOW = pd.Timestamp("2026-12-19 14:00", tz="UTC")


def payload(value, **extra):
    return {"target_day": "2026-12-20", "status": "ok", "value": value, "low": 1.0,
            "high": 200.0, "readings_to": "2026-12-16T12:00:00+00:00", **extra}


def contest_result(lead="first", useful=True):
    return {"contest": {"lead": lead, "useful": useful, "days": 70, "mae": 7.0,
                        "gain": 0.2}}


def ahead(first, second):
    feed = by_path("feed_t", "data/forecast_feed.py")
    return feed.choose(feed.current(first, NOW), second, NOW)


@pytest.mark.parametrize("lead,value", [("first", 60), ("second", 50), ("average", 55),
                                        ("nonsense", 60), (None, 60)])
def test_the_leader_is_the_number_at_the_top(lead, value):
    got = ahead(payload(60.0), payload(50.0, **contest_result(lead)))
    assert got["value"] == value
    assert got["contest"] == {"first": 60, "second": 50, "average": 55}


@pytest.mark.parametrize("second", [
    None, payload(50.0), payload(50.0, **contest_result("second", False)),
    payload("x", **contest_result("second")), payload(50.0, contest="x"),
    payload(50.0, contest={"lead": "second", "useful": True}),
    payload(50.0, **contest_result("second")) | {"target_day": "2026-12-19"},
    payload(50.0, **contest_result("second")) | {"status": "unavailable", "reason": "r"}])
def test_anything_odd_leaves_the_first_model_in_charge(second):
    got = ahead(payload(60.0), second)
    assert got["value"] == 60 and "contest" not in got


OUT = payload(60.0) | {"status": "unavailable", "reason": "outage"}


def test_a_leading_second_model_covers_an_outage():
    assert ahead(OUT, payload(50.0, **contest_result("second")))["value"] == 50
    assert not ahead(OUT, payload(50.0, **contest_result("average")))["ok"]
    assert not ahead(OUT, payload(50.0, **contest_result("first")))["ok"]


def test_second_model_failure_never_stops_the_first(script_module, monkeypatch, tmp_path):
    pub = script_module("20_publish_forecast.py", "contest_pub")
    calls = []

    def forecast(folder, script="19", *args):
        calls.append(script)
        if script.startswith("23"):
            raise RuntimeError("boom")
    (tmp_path / "locked.json").write_text("{}")
    monkeypatch.setattr(pub, "LOCK", tmp_path / "locked.json")
    monkeypatch.setattr(pub, "LOG", tmp_path / "x.log")
    monkeypatch.setattr(pub, "prepare", lambda: tmp_path)
    monkeypatch.setattr(pub, "make_forecast", forecast)
    monkeypatch.setattr(pub, "publish", lambda f: calls.append("publish"))
    pub.main()
    assert calls == ["19", "publish", "23_contest.py"]


def test_app_table_matches_the_report():
    d = pd.read_csv(ROOT / "reports" / "contest_backtest.csv", index_col="day")
    miss = d[["persistence", "first", "second", "average"]].sub(d["actual"], axis=0)
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    shown = next(ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "CONTEST")
    assert np.allclose(list(shown.values()), miss.abs().mean(), atol=0.006)


def test_the_frozen_model_is_the_one_that_was_scored(contest):
    assert contest.locked()["lead"] == "first"
