"""
The weekly toxin and algae columns of final_output.parquet, from the raw CSVs in data/raw.

Used offline by rebuild_final_output.py and live/results.py. The full build, which downloaded the
satellite, climate and river columns, is last at commit 3aaa2c64.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
from forecasting.measurements import parse_da_values, parse_dates, parse_pn_values

# Some raw files mix date formats, so each date is parsed on its own
warnings.filterwarnings("ignore", message="Could not infer format")
HARVEST_DATE = ["Harvest Month", "Harvest Date", "Harvest Year"]


def _weekly_max(files: dict[str, str], suffix: str, column: str, read) -> pd.DataFrame:
    """The highest value per ISO week and site. ``read`` returns a file's dates and values, or
    None for a column it does not find."""
    frames = []
    for name, path in files.items():
        table = pd.read_csv(path, low_memory=False)
        dates, values = read(table)
        if dates is None or values is None:
            # A skipped beach would be filled with zeros
            raise ValueError(f"{path}: no date or no {column} column in {list(table.columns)}")
        site = name.removesuffix(suffix).replace("-", " ").title()
        frames.append(pd.DataFrame({"Year-Week": dates.dt.strftime("%G-%V"), "Site": site, column: values}))
    return pd.concat(frames, ignore_index=True).dropna().groupby(["Year-Week", "Site"])[column].max().reset_index()


def process_da(files: dict[str, str]) -> pd.DataFrame:
    """Weekly maximum DA per site (columns Year-Week, Site, DA_Levels)."""
    def read(table):
        dates = None
        if "CollectDate" in table:
            dates = parse_dates(table["CollectDate"])
        elif all(c in table for c in HARVEST_DATE):
            month, day, year = (table[c].astype(str) for c in HARVEST_DATE)
            dates = pd.to_datetime(month + " " + day + ", " + year, format="%B %d, %Y", errors="coerce")
        column = next((c for c in ("Domoic Result", "Domoic Acid") if c in table), None)
        return dates, None if column is None else parse_da_values(table[column])

    return _weekly_max(files, "-da", "DA_Levels", read)


def process_pn(files: dict[str, str]) -> pd.DataFrame:
    """Weekly maximum Pseudo-nitzschia count per site (columns Year-Week, Site, PN_Levels)."""
    def read(table):
        columns = [c for c in table if "pseudo" in c.lower() and "nitzschia" in c.lower()]
        return (parse_dates(table["Date"]) if "Date" in table else None,
                parse_pn_values(table[columns[0]]) if len(columns) == 1 else None)

    return _weekly_max(files, "-pn", "PN_Levels", read)


def _decay_fill(series: pd.Series, chunk_weeks: int, rate: float) -> np.ndarray:
    """Fill each gap with the last value, decaying by ``rate`` per week. After ``chunk_weeks`` the
    last filled week becomes the new start, so a gap of any length is filled."""
    filled = series.to_numpy(dtype=float, copy=True)
    last, weeks = np.nan, 0
    for i, value in enumerate(filled):
        if not np.isnan(value):
            last, weeks = value, 0
            continue
        weeks += 1
        filled[i] = last * np.exp(-rate * weeks)
        if weeks == chunk_weeks:
            last, weeks = filled[i], 0
    return filled


def compile_da_pn(weeks: pd.DataFrame, da: pd.DataFrame, pn: pd.DataFrame) -> pd.DataFrame:
    """``weeks`` (columns Date and Site, one row per week) with gap-filled DA_Levels and PN_Levels.
    Weeks before a site's first measurement become 0."""
    out = weeks
    for measured in (da, pn):
        monday = pd.to_datetime(measured["Year-Week"] + "-1", format="%G-%V-%w")
        out = out.merge(measured.assign(Date=monday).drop(columns="Year-Week"), on=["Date", "Site"], how="left")
    out = out.sort_values(["Site", "Date"])
    for column, chunk, rate in (("DA_Levels", config.DA_MAX_GAP_WEEKS, config.DA_DECAY_RATE),
                                ("PN_Levels", config.PN_MAX_GAP_WEEKS, config.PN_DECAY_RATE)):
        out[column] = out.groupby("Site")[column].transform(_decay_fill, chunk, rate).fillna(0)
    return out
