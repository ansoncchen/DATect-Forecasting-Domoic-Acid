"""Run engine code in a fresh Python process, so each run imports config.py anew."""
from __future__ import annotations

import os
import subprocess
import sys


def run_python(code: str, env_overrides: dict[str, str], timeout: int) -> subprocess.CompletedProcess:
    """Run ``code`` with ``python -c`` and the current env plus ``env_overrides``."""
    return subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, **env_overrides},
        stdout=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
