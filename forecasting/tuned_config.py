"""Single source of truth for tuned hyperparameters.

Loads ``config/tuned_hyperparameters.json`` once per process; ``config.py`` reads
its values from here instead of holding literals.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_PATH = _REPO_ROOT / "config" / "tuned_hyperparameters.json"


@lru_cache(maxsize=1)
def load_tuned(path: str | Path | None = None) -> Dict[str, Any]:
    """Load tuned_hyperparameters.json. Cached per-process (single read)."""
    p = Path(path) if path else _DEFAULT_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"Tuned hyperparameters JSON not found at {p}. "
            "Restore it from git."
        )
    with open(p) as f:
        return json.load(f)


def get_global() -> Dict[str, Any]:
    """Global tunable config block (XGB defaults, spike thresholds, etc.)."""
    return load_tuned()["global"]


def get_eval_windows() -> Dict[str, str]:
    """Canonical train/val/test chronological split dates."""
    return load_tuned()["eval_windows"]
