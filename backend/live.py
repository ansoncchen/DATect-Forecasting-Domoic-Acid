"""The daily update's files (live/update.py), read from the ``live-data`` branch.

The daily job writes them to GitHub, so new forecasts reach the site without a deploy.
``latest`` is what This week shows; ``weeks`` continues the committed dataset, the precomputed
store and the evaluation from ``config.DATASET_END`` to now. A failed download serves the last
good copy; the page itself says when updates have stopped.
"""
import logging
import os
import threading
import time

import pandas as pd
import requests

import config
from backend.band import forecast_band
from backend.records import decode

logger = logging.getLogger(__name__)

URL = os.getenv("DATECT_LIVE_URL",
                "https://raw.githubusercontent.com/ansoncchen/DATect-Forecasting-Domoic-Acid/live-data")
REFRESH_SECONDS = 600
RETRY_SECONDS = 15  # after a failed first download, when there is nothing to show


class LiveFile:
    """One JSON file of the branch, kept in memory."""

    def __init__(self, name: str, keys: set):
        self.name, self.keys = name, keys
        self.lock = threading.Lock()
        self.checked, self.body = None, None

    def get(self) -> dict | None:
        """The newest copy, about ``REFRESH_SECONDS`` old at most; None if none was ever read.

        While one request downloads, the others get the copy in memory; they wait only if there is none.
        """
        if not self.lock.acquire(blocking=self.body is None):
            return self.body
        try:
            now = time.monotonic()
            wait = RETRY_SECONDS if self.body is None else REFRESH_SECONDS
            if self.checked is None or now - self.checked >= wait:
                self.checked = now
                try:
                    response = requests.get(f"{URL}/{self.name}", timeout=8)
                    response.raise_for_status()
                    body = response.json()
                    if not self.keys <= set(body):
                        raise ValueError("not an update file")
                    self.body = body
                except (requests.RequestException, ValueError, TypeError) as e:
                    logger.warning("live %s not read: %s", self.name, e)
            return self.body
        finally:
            self.lock.release()


LATEST = LiveFile("latest.json", {"issued", "target", "sites", "score"})
WEEKS = LiveFile("weeks.json", {"dataset_end", "latest_week", "forecasts", "history", "results"})


def weeks() -> dict | None:
    """weeks.json, unless it continues another dataset than this one (a deploy in between)."""
    body = WEEKS.get()
    return body if body and body["dataset_end"] == config.DATASET_END else None


def forecast(site: str, week) -> dict | None:
    """The engine's output for a week after the committed dataset, or None."""
    if pd.Timestamp(week) < pd.Timestamp(config.DATASET_END):
        return None
    day = pd.Timestamp(week).date().isoformat()
    for row in (weeks() or {"forecasts": []})["forecasts"]:
        if row["site"] == site and row["date"] == day:
            return decode(row["result"])
    return None


def measurements() -> pd.DataFrame:
    """Results after the committed dataset, in ``load_raw_da_measurements``'s columns."""
    rows = pd.DataFrame((weeks() or {"results": []})["results"], columns=["date", "site", "value"])
    return rows.assign(date=pd.to_datetime(rows["date"])).rename(columns={"value": "da_raw"})


def history(site: str) -> pd.DataFrame:
    """Their forecasts, as rows of the committed all-years run with its band."""
    rows = pd.DataFrame([r for r in (weeks() or {"history": []})["history"] if r["site"] == site])
    for column in ("date", "anchor_date"):
        if len(rows):
            rows[column] = pd.to_datetime(rows[column])
    if len(rows):  # the daily update saves the 80% band only
        inner = [(forecast_band(r.predicted_da, r.anchor_date) or {}).get("inner", {}) for r in rows.itertuples()]
        rows["inner_lo"], rows["inner_hi"] = [b.get("lo") for b in inner], [b.get("hi") for b in inner]
    return rows
