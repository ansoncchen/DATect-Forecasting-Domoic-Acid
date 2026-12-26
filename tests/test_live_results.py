"""Parsing of the public result pages (live/results.py), on made-up samples."""
import json

import pandas as pd
import pytest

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
