"""The dashboard's tests read saved API answers (frontend/src/services/__fixtures__).
They must keep the fields the API sends. Save them again after a change with
``python -m tests.test_frontend_fixtures``, then update contract.test.js."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

FIXTURES = Path(__file__).resolve().parents[1] / "frontend" / "src" / "services" / "__fixtures__"
NEWPORT = {"site": "Newport", "task": "regression", "model": "ensemble"}
REQUESTS = {
    "config": ("GET", "/api/config", {}),
    "sites": ("GET", "/api/sites", {}),
    "summary": ("GET", "/api/metrics/summary", {}),
    "track_record": ("GET", "/api/track-record", {"window": "holdout"}),
    "history": ("GET", "/api/sites/Newport/history", {"since": "2019-01-01", "until": "2023-11-30"}),
    "all_sites": ("GET", "/api/forecast/all", {"date": "2023-12-25"}),
    "forecast": ("POST", "/api/forecast/enhanced", {"date": "2023-12-25", **NEWPORT}),
    "forecast_noband": ("POST", "/api/forecast/enhanced", {"date": "2005-10-31", **NEWPORT}),
    "forecast_failed": ("POST", "/api/forecast/enhanced", {"date": "2003-01-06", **NEWPORT}),
}


def answer(client, name):
    method, url, values = REQUESTS[name]
    response = client.request(method, url, **{"json" if method == "POST" else "params": values})
    assert response.status_code == 200, response.text
    body = response.json()
    if name == "track_record":
        body["rows"] = body["rows"][:5]
    return body


def fields(value):
    """The names in an answer, without its values."""
    if isinstance(value, dict):
        return {key: fields(item) for key, item in value.items()}
    return [fields(value[0])] if isinstance(value, list) and value else None


@pytest.fixture(scope="module")
def client():
    from backend import api
    with TestClient(api.app) as c:
        yield c


@pytest.mark.parametrize("name", REQUESTS)
def test_saved_answers_have_the_fields_the_api_sends(client, name):
    assert fields(json.loads((FIXTURES / f"{name}.json").read_text())) == fields(answer(client, name))


if __name__ == "__main__":
    import os
    os.environ["DATECT_LIVE_URL"] = "http://127.0.0.1:9"  # as in conftest.py
    from backend import api
    with TestClient(api.app) as c:
        for fixture in REQUESTS:
            (FIXTURES / f"{fixture}.json").write_text(json.dumps(answer(c, fixture), indent=1) + "\n")
