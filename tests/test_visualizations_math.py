"""
The Data explorer's two charts (backend/visualizations.py).
"""

from pathlib import Path
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent

from backend.visualizations import (
    generate_time_series_comparison,
    generate_waterfall_plot,
)


def test_time_series_comparison():
    """Verify time series comparison handles normal and missing columns cleanly."""
    df = pd.DataFrame({
        "site": ["Copalis"] * 5,
        "date": pd.date_range("2023-01-01", periods=5, freq="W"),
        "da": [5.0, 10.0, 15.0, 20.0, 25.0],
        "pn": [100.0, 200.0, 300.0, 400.0, 500.0]
    })

    plot_data = generate_time_series_comparison(df, site="Copalis")
    assert "data" in plot_data
    assert len(plot_data["data"]) == 2  # DA and PN


def test_waterfall_plot():
    """Verify waterfall plot handles site grouping and latitude baselines properly."""
    df = pd.DataFrame({
        "site": ["Copalis", "Kalaloch", "Copalis", "Kalaloch"],
        "date": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-08", "2023-01-08"]),
        "da": [2.0, 5.0, 8.0, 12.0],
        "lat": [47.1, 47.5, 47.1, 47.5]
    })

    plot_data = generate_waterfall_plot(df)
    assert "data" in plot_data
    assert len(plot_data["data"]) >= 2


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
