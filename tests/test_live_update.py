"""The daily update (live/update.py) on made-up results: nothing here is a lab value."""
import json

import pandas as pd
import pytest

from backend.records import decode
from live import results, update

D = pd.Timestamp


def rows(*items, source="ODA", site="Newport", place="Seal Rock"):
    out = pd.DataFrame([{"source": source, "site": site, "place": place, "species": "Mussels",
                         "date": D(day), "raw": raw} for day, raw in items])
    return out.assign(value=[float(r.lstrip("<")) for r in out["raw"]])


def test_saved_results_outlive_the_sheet_and_keep_the_day_they_were_first_seen():
    first = update.merge_samples(None, rows(("2030-01-05", "3"), ("2030-02-05", "4")), D("2030-02-10"))
    assert first["first_seen"].isna().all()  # already public when the log began: never scored
    second = update.merge_samples(first, rows(("2030-02-05", "4"), ("2030-02-20", "9")), D("2030-02-25"))
    assert second["date"].tolist() == [D("2030-01-05"), D("2030-02-05"), D("2030-02-20")]
    assert second["first_seen"].isna().tolist() == [True, True, False]
    third = update.merge_samples(second, rows(("2030-02-05", "4"), ("2030-02-20", "9")), D("2030-03-01"))
    assert third["first_seen"].tolist()[-1] == D("2030-02-25")


def test_a_correction_replaces_the_old_value_and_same_day_duplicates_stay():
    old = update.merge_samples(None, rows(("2030-01-05", "3"), ("2030-01-05", "3")), D("2030-01-10"))
    new = update.merge_samples(old, rows(("2030-01-05", "3"), ("2030-01-05", "8")), D("2030-01-20"))
    assert sorted(new["raw"]) == ["3", "8"]
    assert len(update.merge_samples(old, rows(("2030-01-05", "3"), ("2030-01-05", "3")), D("2030-01-20"))) == 2


def test_a_page_that_lost_results_is_refused():
    old = update.merge_samples(None, rows(("2030-01-05", "3"), ("2030-02-05", "4")), D("2030-02-10"))
    with pytest.raises(ValueError, match="fewer results"):
        update.merge_samples(old, rows(("2030-01-05", "3")), D("2030-02-11"))


def forecast_rows(*items):
    return pd.DataFrame([{"issued": D(i), "target": D(i) + update.HORIZON, "site": "Newport", "forecast": f,
                          "last_value": last, "alert": alert} for i, f, last, alert in items])


def test_only_forecasts_saved_before_the_result_was_seen_are_scored():
    samples = rows(("2030-01-08", "30"), ("2030-01-15", "5"), ("2030-01-22", "7"))
    samples["first_seen"] = [D("2030-01-12"), pd.NaT, D("2030-01-15")]
    done = update.scored(forecast_rows(("2030-01-01", 22.0, 10.0, True), ("2030-01-08", 6.0, 30.0, True),
                                       ("2030-01-15", 7.0, 5.0, False)), samples)
    assert done["issued"].tolist() == [D("2030-01-01")]
    assert update.summary(done) == {"n": 1, "mae": 8.0, "mae_last_value": 20.0, "rises": 1, "rises_caught": 1,
                                    "alarms": 1, "alarms_followed": 1}
    assert update.summary(done.iloc[:0]) == {"n": 0}


@pytest.fixture
def no_model(monkeypatch):
    """An update whose pages and forecasts are made up, so only the bookkeeping runs."""
    pages = {"rows": rows(("2030-01-05", "<5.5"))}
    monkeypatch.setattr(results, "collect", lambda *a: pages["rows"])
    monkeypatch.setattr(update, "live_engine", lambda *a: None)
    monkeypatch.setattr(update, "past_weeks", lambda *a: {"forecasts": []})
    calls = []

    def issue(engine, today, commit):
        calls.append(today)
        return pd.DataFrame([{"issued": today, "target": today + update.HORIZON, "site": "Newport", "forecast": 4.9605388925090255,
                              "lo": 0.0, "hi": 5.0, "score": 0.05, "alert": False, "level": "Quiet", "last_value": 0.0,
                              "last_date": D("2030-01-05"), "commit": commit}], columns=update.FORECAST_COLUMNS)

    monkeypatch.setattr(update, "issue", issue)
    return pages, calls


def test_a_second_run_the_same_day_keeps_what_was_issued(no_model, tmp_path):
    _, calls = no_model
    update.update(tmp_path, tmp_path, D("2030-01-10"), "a")
    before = (tmp_path / "forecasts.csv").read_bytes()
    update.update(tmp_path, tmp_path, D("2030-01-10"), "b")
    assert calls == [D("2030-01-10")] and (tmp_path / "forecasts.csv").read_bytes() == before
    update.update(tmp_path, tmp_path, D("2030-01-11"), "b")
    after = (tmp_path / "forecasts.csv").read_bytes()
    assert after.startswith(before) and after.count(b"issued") == 1  # earlier rows never change


def test_latest_shows_a_non_detect_as_printed_and_every_beach(no_model, tmp_path):
    update.update(tmp_path, tmp_path, D("2030-01-10"), "a")
    latest = json.loads((tmp_path / "latest.json").read_text())
    assert "cannot be guaranteed by WDFW" in " ".join((tmp_path / "README.md").read_text().replace(">", " ").split())
    assert latest["target"] == "2030-01-17" and len(latest["sites"]) == 10
    newport = next(s for s in latest["sites"] if s["site"] == "Newport")
    assert newport["results"] == [{"date": "2030-01-05", "value": 5.5, "printed": "<5.5", "species": "Mussels"}]
    assert [s["site"] for s in latest["sites"] if s["forecast"]] == ["Newport"]


def test_a_failed_update_writes_nothing(no_model, tmp_path, monkeypatch):
    def broken(*a):
        raise ValueError("the page layout changed")

    monkeypatch.setattr(results, "collect", broken)
    with pytest.raises(ValueError):
        update.update(tmp_path, tmp_path, D("2030-01-10"), "a")
    assert not list(tmp_path.iterdir())


def test_a_repeated_oregon_non_detect_costs_the_last_value_nothing(tmp_path, monkeypatch):
    """The score must use the 0 the model gets for "<5.5", or it would favour the model."""
    sheet = pd.DataFrame({"date": [D("2030-01-08")], "place": ["Seal Rock"], "species": ["Mussels"], "raw": ["<5.5"]})
    monkeypatch.setattr(results, "parse_oregon", lambda text: sheet)
    monkeypatch.setattr(results, "oregon_text", lambda folder: "")
    monkeypatch.setattr(results, "WDFW_PAGES", {})
    samples = results.collect(tmp_path, tmp_path).assign(first_seen=D("2030-01-12"))
    s = update.summary(update.scored(forecast_rows(("2030-01-01", 1.2, 0.0, False)), samples))
    assert s["mae_last_value"] == 0 and s["mae"] == pytest.approx(1.2)


def wdfw(beach, *items):
    return rows(*items, source="WDFW", site=beach, place=beach)


def test_one_washington_page_that_lost_results_is_refused_though_the_others_are_current():
    many = [(f"2030-01-{d:02d}", "3") for d in range(1, 21)]
    saved = update.merge_samples(None, pd.concat([wdfw("a", *many), wdfw("b", *many)]), D("2030-01-21"))
    for left in (many[:-1], many[:-5], []):
        pages = pd.concat([wdfw("a", *many), wdfw("b", *left)]) if left else wdfw("a", *many)
        with pytest.raises(ValueError, match="b: the page has fewer"):
            update.merge_samples(saved, pages, D("2030-01-22"))


def test_a_corrected_newest_date_is_accepted():
    saved = update.merge_samples(None, rows(("2030-01-05", "3"), ("2030-02-05", "4")), D("2030-02-10"))
    fixed = update.merge_samples(saved, rows(("2030-01-05", "3"), ("2030-02-04", "4")), D("2030-02-11"))
    assert fixed["date"].max() == D("2030-02-04") and len(fixed) == 2


def test_an_impossible_date_neither_stops_the_update_nor_erases_saved_history(capsys):
    today = D("2030-03-01")
    saved = update.merge_samples(None, rows(("2029-01-20", "7"), ("2029-02-20", "3"), ("2030-02-05", "4")), today)
    page = rows(("2019-02-20", "3"), ("2029-03-20", "2"), ("2030-02-05", "4"), ("2031-02-20", "9"))
    merged = update.merge_samples(saved, update.plausible(page, today), today)
    assert merged["date"].tolist() == [D("2029-01-20"), D("2029-02-20"), D("2029-03-20"), D("2030-02-05")]
    assert "::warning::left out 2 results" in capsys.readouterr().out


def test_a_sheet_that_cuts_its_oldest_date_part_way_keeps_the_saved_rows():
    saved = update.merge_samples(None, rows(("2030-01-05", "3"), ("2030-01-05", "8"), ("2030-02-05", "4")), D("2030-02-10"))
    merged = update.merge_samples(saved, rows(("2030-01-05", "8"), ("2030-02-05", "4")), D("2030-02-11"))
    assert sorted(merged["raw"]) == ["3", "4", "8"]


def test_past_weeks_match_the_engine_and_stop_without_a_recent_result(tmp_path):
    """The weeks after the committed dataset: same engine call as the store, 45-day limit, no peeking."""
    end = pd.Timestamp(results.LIVE_START)
    rows = pd.DataFrame([{"source": "WDFW", "site": "Copalis", "place": "copalis", "species": "Razor Clams",
                          "date": end + pd.Timedelta(days=d), "raw": raw, "value": float(raw)}
                         for d, raw in ((2, "4.0"), (16, "31.0"))])
    today = end + pd.Timedelta(days=21)
    engine = update.live_engine(rows, today, tmp_path)
    out = update.past_weeks(engine, rows, today)
    mine = {f["date"]: decode(f["result"]) for f in out["forecasts"] if f["site"] == "Copalis"}
    assert sorted(mine) == [str((end + pd.Timedelta(days=7 * i)).date()) for i in range(4)]
    assert mine[str(today.date())]["naive_prediction"] == 4.0  # the 31 of five days before is not known yet
    assert "Quinault" not in {f["site"] for f in out["forecasts"]}
    assert [(h["actual_da"], h["naive_prediction"]) for h in out["history"]][1] == (31.0, 4.0)
    assert out["results"][-1] == {"site": "Copalis", "date": str((end + pd.Timedelta(days=16)).date()), "value": 31.0}

    issued = update.issue(engine, today, "x").set_index("site").loc["Copalis"]
    core = engine._point_forecast({"date": today + update.HORIZON, "site": "Copalis", "da_raw": float("nan")},
                                  engine._feature_frame_cache)
    assert core["predicted_da"] != core["predicted_da_rf"]  # XGBoost's value is not the published one
    assert issued["forecast"] == core["predicted_da_rf"]
    assert issued["last_value"] == 31.0 and issued["last_date"] == end + pd.Timedelta(days=16)


def test_an_old_result_that_differs_from_the_committed_files_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(update, "load_raw_da_measurements", lambda: pd.DataFrame(
        {"site": ["Newport"] * 2, "date": [D("2024-01-08"), D("2024-01-15")], "da_raw": [3.0, 4.0]}))
    update.warn_old_results(rows(("2024-01-08", "3"), ("2024-01-15", "9"), ("2024-01-22", "5"), ("2030-01-05", "8")))
    out = capsys.readouterr().out
    assert "::warning::" in out and "Newport 2024-01-15, Newport 2024-01-22" in out
    assert "2024-01-08" not in out and "2030" not in out
    update.warn_old_results(rows(("2024-01-08", "3")))
    assert capsys.readouterr().out == ""
