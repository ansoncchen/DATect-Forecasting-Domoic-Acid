"""The daily update's latest.json (live/update.py), read from the ``live-data`` branch.

The daily job writes that file to GitHub, so new forecasts reach the site without a deploy.
A failed download serves the last good copy; the page itself says when updates have stopped.
"""
import logging
import os
import threading
import time

import requests

logger = logging.getLogger(__name__)

URL = os.getenv("DATECT_LIVE_URL",
                "https://raw.githubusercontent.com/ansoncchen/DATect-Forecasting-Domoic-Acid/live-data/latest.json")
REFRESH_SECONDS = 600
RETRY_SECONDS = 15  # after a failed first download, when there is nothing to show
_lock = threading.Lock()
_state = {"checked": None, "body": None}


def latest() -> dict | None:
    """The newest update, about ``REFRESH_SECONDS`` old at most; None if none was ever read.

    While one request downloads, the others get the copy in memory; they wait only if there is none.
    """
    if not _lock.acquire(blocking=_state["body"] is None):
        return _state["body"]
    try:
        now = time.monotonic()
        wait = RETRY_SECONDS if _state["body"] is None else REFRESH_SECONDS
        if _state["checked"] is None or now - _state["checked"] >= wait:
            _state["checked"] = now
            try:
                response = requests.get(URL, timeout=8)
                response.raise_for_status()
                body = response.json()
                if not {"issued", "target", "sites", "score"} <= set(body):
                    raise ValueError("not an update file")
                _state["body"] = body
            except (requests.RequestException, ValueError, TypeError) as e:
                logger.warning("live update not read: %s", e)
        return _state["body"]
    finally:
        _lock.release()
