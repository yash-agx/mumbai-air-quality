"""The live score: late forecasts never count, and the rule is applied as written."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def live(script_module):
    return script_module("21_score_live.py", "live")


@pytest.fixture(scope="module")
def boot(script_module):
    return script_module("18_forecast_checks.py", "live_checks").calendar_bootstrap


def row(day, issued, status="ok", value=60.0):
    n = value if status == "ok" else None
    return {"target_day": day, "issued_at": issued, "status": status, "value": n,
            "low": 45.0, "high": 80.0, "latest": 66.0}


def test_days_are_sorted_into_the_right_kind(live):
    log = pd.DataFrame([
        row("2026-12-18", "2026-12-17T13:47:00+00:00"),              # before the period
        row("2026-12-19", "2026-12-18T13:47:00+00:00"),              # in time
        row("2026-12-20", "2026-12-19T18:29:59+00:00"),              # 23:59:59 IST
        row("2026-12-21", "2026-12-20T18:30:00+00:00"),              # midnight: late
        row("2026-12-22", "2026-12-21T13:47:00+00:00", "unavailable"),
        row("2026-12-23", "2026-12-22T13:47:00+00:00", "unavailable"),
        row("2026-12-23", "2026-12-22T16:17:00+00:00")])             # second try worked
    ok, n = live.sort_log(log)
    assert [f"{d:%d}" for d in ok.index] == ["19", "20", "23"]
    assert (n["forecast late"], n["unavailable"]) == (1, 1)
    assert n["no run"] == n["days in the period"] - 5


def frames(live, n, model_error, base_error):
    days = pd.date_range(live.START, periods=n)
    noise = np.random.default_rng(0).normal(0, 0.5, n)
    actual = pd.Series(60.0, index=days, name="actual")
    return pd.DataFrame({"value": 60 + model_error + noise, "low": 40.0, "high": 80.0,
                         "latest": 60 + base_error}, index=days), actual


@pytest.mark.parametrize("n,model,base,verdict", [
    (80, 5, 8, "pass"), (80, 8, 8, "fail"), (80, 7.8, 8, "fail"),
    (59, 5, 8, "no verdict (too few days)")])
def test_verdict(live, boot, n, model, base, verdict):
    assert live.score(*frames(live, n, model, base), boot)[0]["verdict"] == verdict


def test_days_without_an_actual_value_are_not_scored(live, boot):
    f, actual = frames(live, 80, 5, 8)
    assert live.score(f, actual.iloc[10:], boot)[0]["days"] == 70


def test_actuals_match_the_back_test(live, script_module):
    fc = script_module("17_forecast.py", "live_fc")
    got = live.daily_actual(fc, fc.read_panel(fc.EXTENSION))
    old = pd.read_csv(live.ROOT / "reports" / "forecast_daily.csv", parse_dates=["day"])
    old = old[old["version"] == "B"].set_index("day")["target"]
    assert np.allclose(got.loc[old.index], old, atol=0.006)


def test_it_will_not_score_early(live, monkeypatch):
    monkeypatch.setattr(live, "SCORE_FROM", pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1))
    with pytest.raises(SystemExit, match="scored on or after"):
        live.main()


def test_report_can_be_written(live, boot, monkeypatch, tmp_path):
    monkeypatch.setattr(live, "REPORT", tmp_path / "r.md")
    result, d = live.score(*frames(live, 80, 5, 8), boot)
    live.write_report(result, {"no run": 3}, d)
    text = live.REPORT.read_text(encoding="utf-8")
    assert "**Result: pass**, on 80 scored days" in text and "| 2027-01 | 31 |" in text
