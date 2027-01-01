"""
The Data explorer's two charts (backend/visualizations.py).
"""

import pandas as pd
import pytest

from backend.visualizations import (
    generate_time_series_comparison,
    generate_waterfall_plot,
)


def test_time_series_comparison():
    """Each line shows its own column, scaled to 0-1."""
    df = pd.DataFrame({
        "site": ["Copalis"] * 5,
        "date": pd.date_range("2023-01-01", periods=5, freq="W"),
        "da": [5.0, 10.0, 15.0, 20.0, 25.0],
        "pn": [100.0, 500.0, 300.0, None, 200.0]
    })

    plot_data = generate_time_series_comparison(df, site="Copalis")
    da, pn = plot_data["data"]
    assert da["y"] == pytest.approx([0, 0.25, 0.5, 0.75, 1])
    assert pn["y"] == pytest.approx([0, 1, 0.5, 0.25])  # the week without a count is left out
    assert len(da["x"]) == 5 and len(pn["x"]) == 4


def test_waterfall_plot():
    """Each site's line carries that site's DA, drawn up from its latitude's baseline."""
    df = pd.DataFrame({
        "site": ["Copalis", "Kalaloch", "Copalis", "Kalaloch"],
        "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-08", "2023-01-08"]),
        "da": [2.0, 5.0, 8.0, 12.0],
        "lat": [47.1, 47.5, 47.1, 47.5]
    })

    plot_data = generate_waterfall_plot(df)
    lines = {t["name"]: t for t in plot_data["data"] if "customdata" in t}
    assert {name: t["customdata"] for name, t in lines.items()} == {
        "Copalis": [2.0, 8.0], "Kalaloch": [5.0, 12.0]}
    assert lines["Copalis"]["y"] == pytest.approx([47.1 * 3 + 0.02, 47.1 * 3 + 0.08])


def test_weekly_figures_are_labelled_gap_filled():
    """Charts drawn from the gap-filled weekly series say so in their title."""
    df = pd.DataFrame({
        "site": ["Copalis", "Kalaloch"] * 3,
        "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-08", "2023-01-08", "2023-01-15", "2023-01-15"]),
        "da": [2.0, 5.0, 8.0, 12.0, 3.0, 4.0],
        "pn": [100.0, 200.0, 300.0, 400.0, 150.0, 250.0],
        "lat": [47.1, 47.5] * 3,
    })
    comparison = generate_time_series_comparison(df, site="Copalis")["layout"]["title"]
    waterfall = generate_waterfall_plot(df)["layout"]["title"]
    for title in (comparison, waterfall):
        assert "gaps filled" in (title["text"] if isinstance(title, dict) else title)
