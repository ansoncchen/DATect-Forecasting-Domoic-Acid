"""Track record and site history (backend/track_record.py): every number the
dashboard shows is computed here, from the committed chronological runs, and must
equal the reported numbers (docs/CORRECTED_NUMBERS.md, docs/ERROR_BAND.md)."""
import pytest
from fastapi.testclient import TestClient

import config
from backend import track_record as tr
from forecasting.metrics import alert_parts


def test_holdout_summary_matches_the_reported_numbers():
    s = tr.window_summary("holdout")
    assert s["n"] == 420
    assert s["r2"] == pytest.approx([0.4728, 0.2532, 0.6103], abs=5e-4)    # chronological JSON
    assert s["mae"] == pytest.approx([7.2649, 5.9372, 8.6982], abs=5e-4)
    assert s["models"]["ensemble"]["r2"] == pytest.approx(s["r2"][0])
    assert s["models"]["naive"]["r2"] == pytest.approx(0.227, abs=5e-4)   # CORRECTED_NUMBERS
    assert s["onsets"] == {"n": 27, "caught": 20, "quiet": 303, "quiet_alarmed": 116}
    assert s["alarms"] == {"n": 136, "followed_by_jump": 20, "false_below_5": 42,
                           "false_5_to_10": 21, "false_near_miss": 53}
    assert s["band"]["coverage"] == pytest.approx(0.812, abs=5e-4)
    assert s["band"]["coverage_at_onsets"] == pytest.approx(12 / 27)
    assert (s["band"]["inside"], s["band"]["n_banded"], s["band"]["onsets_inside"]) == (341, 420, 12)
    assert s["band"]["median_width"] == pytest.approx(16.80, abs=0.01)
    assert s["levels"] == {"Quiet": {"weeks": 194, "followed_by_jump": 7},
                           "Watch": {"weeks": 71, "followed_by_jump": 7},
                           "Warning": {"weeks": 65, "followed_by_jump": 13}}


def test_validation_and_per_site_reliability():
    v = tr.window_summary("validation")
    assert v["onsets"]["caught"] == 24 and v["band"]["coverage"] == pytest.approx(0.798, abs=5e-4)
    assert v["levels"] == {"Quiet": {"weeks": 386, "followed_by_jump": 10},
                           "Watch": {"weeks": 76, "followed_by_jump": 8},
                           "Warning": {"weeks": 58, "followed_by_jump": 16}}
    assert (v["alarms"]["false_below_5"], v["alarms"]["false_5_to_10"], v["alarms"]["false_near_miss"]) == (47, 22, 41)
    g = tr.window_summary("holdout", "Gold Beach")
    assert g["n"] == 41 and g["band"]["coverage"] == pytest.approx(21 / 41)
    assert g["r2"][0] == pytest.approx(-0.284, abs=5e-4)
    assert tr.window_summary("holdout", "Cannon Beach")["r2"] is None   # 2 rows, no JSON entry


def test_recent_summary_matches_the_reported_numbers():
    s = tr.window_summary("recent")
    assert s["n"] == 428
    assert s["r2"] == pytest.approx([0.2164, -0.4339, 0.4516], abs=5e-4)
    assert s["mae"] == pytest.approx([11.177, 7.967, 14.817], abs=5e-3)
    assert s["models"]["naive"]["r2"] == pytest.approx(0.231, abs=5e-4)
    assert s["models"]["naive"]["mae"] == pytest.approx(10.035, abs=5e-3)
    assert s["onsets"] == {"n": 20, "caught": 18, "quiet": 354, "quiet_alarmed": 89}
    assert (s["band"]["inside"], s["band"]["n_banded"], s["band"]["onsets_inside"]) == (326, 428, 5)


def test_recomputed_alert_equals_the_engines_spike_alert():
    for window in ("holdout", "validation", "recent"):
        rows = tr.window_rows(window)
        for r in rows.itertuples():
            parts = alert_parts(r.spike_probability, r.predicted_da, r.naive_prediction,
                                prob_cutoff=config.SPIKE_ALERT_PROB_THRESHOLD,
                                regression_cutoff=config.SPIKE_REGRESSION_ALERT_THRESHOLD,
                                warning_cutoff=config.ALERT_WARNING_PROB_CUTOFF)
            assert parts["alert"] == bool(r.spike_alert), (window, r.site, r.date)


@pytest.fixture
def client():
    from backend import api
    with TestClient(api.app) as c:
        yield c


def test_track_record_endpoint_returns_rows_and_summaries(client):
    body = client.get("/api/track-record", params={"window": "holdout"}).json()
    assert body["window"] == {"name": "holdout", "start": "2022-01-01", "end": "2024-01-01"}
    assert len(body["rows"]) == 420 and body["summary"]["onsets"]["caught"] == 20
    assert body["per_site"]["Gold Beach"]["band"]["coverage"] == pytest.approx(21 / 41)
    one = client.get("/api/track-record", params={"window": "holdout", "site": "gold-beach"}).json()
    assert {r["site"] for r in one["rows"]} == {"Gold Beach"} and one["summary"]["n"] == 41
    assert client.get("/api/track-record", params={"window": "recent"}).json()["summary"]["n"] == 428


def test_track_record_rejects_unknown_window(client):
    assert client.get("/api/track-record", params={"window": "2015"}).status_code == 422


def test_history_resolves_aliases_and_404s_unknown_sites(client):
    rows = client.get("/api/sites/newport/history", params={"since": "2022-01-01", "until": "2022-12-31"}).json()["rows"]
    assert rows and {r["site"] for r in rows} == {"Newport"}
    assert all("2022-01-01" <= r["date"] <= "2022-12-31" for r in rows)
    assert {"band_lo", "band_hi", "spike_probability", "alert", "level"} <= set(rows[0])
    assert client.get("/api/sites/Atlantis/history").status_code == 404
    assert client.get("/api/track-record", params={"site": "Atlantis"}).status_code == 404


def test_history_with_since_after_until_is_empty(client):
    body = client.get("/api/sites/Newport/history", params={"since": "2023-01-01", "until": "2022-01-01"}).json()
    assert body["rows"] == []


def test_history_rejects_malformed_dates(client):
    assert client.get("/api/sites/Newport/history", params={"since": "garbage"}).status_code == 422
    assert client.get("/api/sites/Newport/history", params={"until": "2022-13-45"}).status_code == 422


def test_r2_is_undefined_on_a_constant_or_tiny_target():
    """Cannon Beach's 11 validation measurements are all zero: R2 means nothing there."""
    cannon = tr.window_rows("validation", "Cannon Beach")
    assert len(cannon) == 11 and cannon["actual_da"].nunique() == 1
    s = tr.window_summary("validation", "Cannon Beach")
    assert s["r2"] is None and s["log_r2"] is None and s["models"] is None
    assert s["mae"] is not None and s["n"] == 11
    assert tr.window_summary("holdout", "Cannon Beach")["models"] is None   # 2 rows
    assert tr.window_summary("holdout", "Gold Beach")["models"]["naive"]["r2"] is not None
