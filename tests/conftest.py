"""Shared pytest fixtures."""
import os

import pytest

# Tests never read the live site's data: nothing listens here, so the API falls back
os.environ["DATECT_LIVE_URL"] = "http://127.0.0.1:9"


@pytest.fixture(scope="class")
def fast_models(request):
    """Shrink every model so integration tests run in seconds, then restore config.

    Model parameter dicts are patched in place with ``setitem`` because several
    modules hold direct references to them; ``undo()`` restores every entry after
    the class. A test class may set ``test_sample_fraction`` to control
    retrospective size.
    """
    import config

    mp = pytest.MonkeyPatch()
    for name in ("XGB_REGRESSION_PARAMS", "RF_REGRESSION_PARAMS", "SPIKE_CLASSIFIER_PARAMS"):
        mp.setitem(getattr(config, name), "n_estimators", 5)
    mp.setattr(config, "ENABLE_PARALLEL", False)
    fraction = getattr(request.cls, "test_sample_fraction", None)
    if fraction is not None:
        mp.setattr(config, "TEST_SAMPLE_FRACTION", fraction)

    yield
    mp.undo()


@pytest.fixture
def fresh_import(monkeypatch):
    """Drop matching modules so a test re-imports them; restore the originals afterwards.

    Without the restore, later tests (and the already-imported engine) would see two
    copies of config / tuned_config and patch the wrong one.
    Usage: ``fresh_import(lambda name: "tuned_config" in name)``.
    """
    import sys

    import forecasting

    def _drop(match):
        for name in [m for m in list(sys.modules) if match(m)]:
            parent, _, child = name.rpartition(".")
            if parent == "forecasting" and hasattr(forecasting, child):
                # re-importing rebinds the package attribute; register the original
                monkeypatch.setattr(forecasting, child, getattr(forecasting, child))
            monkeypatch.delitem(sys.modules, name)

    return _drop
