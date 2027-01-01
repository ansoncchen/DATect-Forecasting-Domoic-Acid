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
    mp.setattr(config, "N_JOBS", 1)  # worker processes would not see the patches
    fraction = getattr(request.cls, "test_sample_fraction", None)
    if fraction is not None:
        mp.setattr(config, "TEST_SAMPLE_FRACTION", fraction)

    yield
    mp.undo()
