"""/api/live serves the daily update and survives a failed download."""
import pytest
import requests
from fastapi.testclient import TestClient

from backend import live
from backend.api import app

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
    monkeypatch.setattr(live, "_state", {"checked": None, "body": None})
    return answers


def test_serves_the_update_and_downloads_it_once(source):
    with TestClient(app) as client:
        assert [client.get("/api/live").json() for _ in range(3)] == [BODY] * 3
    assert source["calls"] == 1


@pytest.mark.parametrize("bad", [requests.ConnectionError("down"), {"message": "Not Found"}, []])
def test_a_failed_refresh_keeps_the_last_good_copy(source, monkeypatch, bad):
    assert live.latest() == BODY
    source["next"] = bad
    monkeypatch.setattr(live, "REFRESH_SECONDS", 0)
    assert live.latest() == BODY and source["calls"] == 2


def test_no_update_at_all_is_a_503(source):
    source["next"] = requests.ConnectionError("down")
    with TestClient(app) as client:
        assert client.get("/api/live").status_code == 503


def test_a_failed_first_download_is_retried_soon(source, monkeypatch):
    source["next"] = requests.ConnectionError("down")
    assert live.latest() is None
    source["next"] = BODY
    monkeypatch.setattr(live, "RETRY_SECONDS", 0)
    assert live.latest() == BODY


def test_a_slow_refresh_does_not_hold_up_other_visitors(source):
    live._state["body"] = BODY
    with live._lock:  # someone else is downloading
        assert live.latest() == BODY
    assert source["calls"] == 0
