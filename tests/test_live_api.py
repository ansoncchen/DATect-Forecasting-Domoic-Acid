"""/api/live serves the daily update and survives a failed download."""
import time

import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

import config
from backend import live
from backend.api import app
from backend.records import encode

BODY = {"issued": "2030-01-10", "target": "2030-01-17", "sites": [], "score": {"n": 0}}


@pytest.fixture
def source(monkeypatch):
    """What GitHub answers: a body, or an exception; counts the downloads."""
    answers = {"next": BODY, "calls": 0}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return answers["next"]

    def get(url, timeout):
        answers["calls"] += 1
        if isinstance(answers["next"], Exception):
            raise answers["next"]
        return Response()

    monkeypatch.setattr(live.requests, "get", get)
    monkeypatch.setattr(live, "LATEST", live.LiveFile("latest.json", live.LATEST.keys))
    return answers


def test_serves_the_update_and_downloads_it_once(source):
    with TestClient(app) as client:
        assert [client.get("/api/live").json() for _ in range(3)] == [BODY] * 3
    assert source["calls"] == 1


def test_the_served_update_has_the_half_of_results_band(source):
    made = {"value": 13.1, "band": {"lo": 0.5, "hi": 29.5}, "score": 0.2, "alert": True, "level": "Watch"}
    source["next"] = {**BODY, "sites": [{"site": "Newport", "results": [], "forecast": made},
                                        {"site": "Quinault", "results": [], "forecast": None}]}
    with TestClient(app) as client:
        newport, quinault = client.get("/api/live").json()["sites"]
    band = newport["forecast"]["band"]
    assert 0.5 < band["inner"]["lo"] < 13.1 < band["inner"]["hi"] < 29.5
    assert quinault["forecast"] is None and "inner" not in made["band"]  # the kept copy is untouched


@pytest.mark.parametrize("bad", [requests.ConnectionError("down"), {"message": "Not Found"}, []])
def test_a_failed_refresh_keeps_the_last_good_copy(source, monkeypatch, bad):
    assert live.LATEST.get() == BODY
    source["next"] = bad
    monkeypatch.setattr(live, "REFRESH_SECONDS", 0)
    assert live.LATEST.get() == BODY and source["calls"] == 2


def test_no_update_at_all_is_a_503(source):
    source["next"] = requests.ConnectionError("down")
    with TestClient(app) as client:
        assert client.get("/api/live").status_code == 503


def test_a_failed_first_download_is_retried_soon(source, monkeypatch):
    source["next"] = requests.ConnectionError("down")
    assert live.LATEST.get() is None
    source["next"] = BODY
    monkeypatch.setattr(live, "RETRY_SECONDS", 0)
    assert live.LATEST.get() == BODY


def test_a_slow_refresh_does_not_hold_up_other_visitors(source):
    live.LATEST.body = BODY
    with live.LATEST.lock:  # someone else is downloading
        assert live.LATEST.get() == BODY
    assert source["calls"] == 0


@pytest.fixture
def weeks(monkeypatch):
    """A daily update that continues the committed dataset by two weeks at Newport."""
    end = pd.Timestamp(config.DATASET_END)
    day = lambda n: (end + pd.Timedelta(days=n)).date().isoformat()  # noqa: E731
    result = {"forecast_date": end + pd.Timedelta(days=7), "anchor_date": end, "site": "Newport", "predicted_da": 9.0,
              "ensemble_prediction": 9.0, "spike_probability": 0.4, "feature_importance": []}
    body = {"dataset_end": config.DATASET_END, "latest_week": day(7),
            "forecasts": [{"site": "Newport", "date": day(7), "result": encode(result)}],
            "results": [{"site": "Newport", "date": day(0), "value": 7.5}],
            "history": [{"date": day(0), "anchor_date": day(-7), "site": "Newport", "actual_da": 7.5, "predicted_da": 6.0,
                         "naive_prediction": 5.0, "spike_probability": 0.2, "spike_alert": True, "band_lo": 1.0,
                         "band_hi": 9.0, "p_exceed": 0.1}]}
    file = live.LiveFile("weeks.json", live.WEEKS.keys)
    file.body, file.checked = body, time.monotonic()
    monkeypatch.setattr(live, "WEEKS", file)
    return body


def test_past_weeks_run_on_into_the_daily_update(weeks):
    with TestClient(app) as client:
        assert client.get("/api/config").json()["latest_forecast_week"] == weeks["latest_week"]
        f = client.post("/api/forecast/enhanced", json={"date": weeks["latest_week"], "site": "Newport"}).json()
        assert f["regression"]["predicted_da"] == 9.0 and f["alert"]["level"] == "Warning"
        assert f["last_measurement"] == {"date": weeks["results"][0]["date"], "value": 7.5}
        rows = client.get("/api/sites/Newport/history", params={"since": "2026-06-01"}).json()["rows"]
        assert rows[-1]["actual_da"] == 7.5 and rows[-1]["level"] == "Watch" and len(rows) > 5
        late = client.post("/api/forecast/enhanced", json={"date": "2027-06-07", "site": "Newport"}).json()
        assert not late["success"] and "past the newest data" in late["error"]


@pytest.mark.parametrize("days, model", [(8, "ensemble"), (7, "linear")])
def test_no_forecast_that_would_ignore_the_newest_results(weeks, days, model):
    """After the committed dataset the engine here knows less than the daily update."""
    weeks["latest_week"] = "2027-01-04"
    date = (pd.Timestamp(config.DATASET_END) + pd.Timedelta(days=days)).date().isoformat()
    with TestClient(app) as client:
        f = client.post("/api/forecast/enhanced", json={"date": date, "site": "Newport", "model": model}).json()
    assert not f["success"] and "only the daily update's weekly" in f["error"]
    assert f["last_measurement"]["value"] == 7.5


def test_new_results_show_without_a_restart(weeks):
    from backend import api
    before = api._recent_measurements("Newport", config.DATASET_END, 1)
    weeks["results"].append({"site": "Newport", "date": config.DATASET_END, "value": 88.0})
    weeks["results"].pop(0)
    assert before[0]["value"] == 7.5 and api._recent_measurements("Newport", config.DATASET_END, 1)[0]["value"] == 88.0


def test_an_update_for_another_dataset_is_ignored(weeks):
    weeks["dataset_end"] = "2020-01-06"
    assert live.weeks() is None and live.measurements().empty and live.history("Newport").empty


def test_no_forecast_without_a_recent_result():
    with TestClient(app) as client:
        f = client.post("/api/forecast/enhanced", json={"date": "2025-06-02", "site": "Quinault"}).json()
    assert not f["success"] and "No recent result" in f["error"]
