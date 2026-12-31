"""Parsing of the public result pages (live/results.py), on made-up samples."""
import json

import pandas as pd
import pytest

import config
from forecasting.raw_data_forecaster import load_raw_da_measurements
from live import results

SHEET = """\
DATE LOCATION                      ZONE       SPECIES       PST        DA
1/9/30   Clatsop Beaches, Sunset Beach   A     Razor Clams   <35.0      <5.5
         Seal Rock State Park            F     Mussels         -        12.
         Coos North Jetty Spit           I     Razor Clams              7.0
     Food Safety Program - footer                                  Page 1 of 2
\f         Whiskey Run/Facerock            I     Mussels       <35.0       -

12/24/29 Gold Beach                      L     Razor Clams     50        140
"""


def test_oregon_sheet_rows_dates_and_columns():
    d = results.parse_oregon(SHEET)
    assert d["raw"].tolist() == ["<5.5", "12.", "7.0", "-", "140"]
    assert d["pst"].tolist()[2] is None  # a blank PST cell must not swallow the DA value
    assert d["date"].dt.strftime("%Y-%m-%d").tolist() == ["2030-01-09"] * 4 + ["2029-12-24"]
    assert [results.oregon_site(p) for p in d["place"]] == ["Clatsop Beach", "Newport", "Coos Bay", None, "Gold Beach"]


def test_oregon_row_after_a_gap_without_a_date_is_refused():
    with pytest.raises(ValueError, match="without a date"):
        results.parse_oregon(SHEET.replace("12/24/29", "        "))


def test_wdfw_page_keeps_same_day_samples_and_refuses_a_changed_layout():
    chart = {"labelsAll": ["x", "2030-01-02", "2030-01-02"], "dataAll": ["Level (ppm)", "0.5", "21.0"]}
    page = ('<script type="application/json" data-drupal-selector="drupal-settings-json">'
            + json.dumps({"wdfwDataDomoic": chart}) + "</script>")
    d = results.parse_wdfw(page)
    assert d["raw"].tolist() == ["0.5", "21.0"] and (d["date"] == pd.Timestamp("2030-01-02")).all()
    with pytest.raises(ValueError, match="layout"):
        results.parse_wdfw("<html></html>")


def test_each_wdfw_page_is_its_own_beach():
    assert all(page.replace("-", " ").title() == site for page, site in results.WDFW_PAGES.items())


@pytest.fixture
def extended(tmp_path):
    """The committed files with one made-up non-detect of each state after them."""
    day = results.LIVE_START + pd.Timedelta(days=1)
    rows = pd.DataFrame({"source": ["ODA", "WDFW"], "site": ["Newport", "Copalis"], "date": [day, day],
                         "raw": ["<5.5", "<1"]})
    rows["value"] = results.values(rows)
    return rows, results.write_extended_csvs(rows, tmp_path)


def test_non_detects_reach_the_model_as_the_score_counts_them(extended, monkeypatch):
    rows, files = extended
    monkeypatch.setattr(config, "ORIGINAL_DA_FILES", files)
    m = load_raw_da_measurements()
    new = m[m["date"] >= results.LIVE_START].set_index("site")["da_raw"]
    assert new.to_dict() == {"Newport": 0.0, "Copalis": 0.5}
    assert rows["value"].tolist() == [0.0, 0.5]


def test_a_changed_committed_result_stops_the_update(extended):
    rows, files = extended
    today = results.LIVE_START + pd.Timedelta(days=7)
    assert len(results.extend_weekly_table(rows, files, today)) > 0
    with open(files["newport"], newline="") as f:
        lines = f.read().splitlines(keepends=True)
    i = next(i for i, line in enumerate(lines) if ",2019," in line)
    lines[i] = lines[i].rsplit(",", 1)[0] + ",999\n"
    with open(files["newport"], "w", newline="") as f:
        f.writelines(lines)
    with pytest.raises(AssertionError, match="rebuilt da column differs"):
        results.extend_weekly_table(rows, files, today)


def test_a_sample_that_was_not_collected_has_no_value_and_unknown_marks_stop_the_update(tmp_path, monkeypatch):
    page = ('<script data-drupal-selector="drupal-settings-json">{"wdfwDataDomoic": '
            '{"labelsAll": ["x", "2026-12-21"], "dataAll": ["DA", "3"]}}</script>')
    for name in results.WDFW_PAGES:
        (tmp_path / f"{name}.html").write_text(page)
    sheet = "12/24/26 Gold Beach      L     Mussels     <33.1      <5.5\n         Gold Beach      L     Razor Clams     *      {}\n"
    monkeypatch.setattr(results, "oregon_text", lambda folder: sheet.format("*"))
    oregon = results.collect(tmp_path, tmp_path).query("source == 'ODA'")
    assert oregon["value"].iloc[0] == 0 and pd.isna(oregon["value"].iloc[1])
    monkeypatch.setattr(results, "oregon_text", lambda folder: sheet.format("?"))
    with pytest.raises(ValueError, match="unknown DA values"):
        results.collect(tmp_path, tmp_path)
