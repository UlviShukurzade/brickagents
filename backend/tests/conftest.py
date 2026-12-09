import os
import sys
import tempfile
from pathlib import Path

# every test run gets its own empty data folder: the owner's projects are never touched
os.environ["BRICKAGENTS_DATA"] = tempfile.mkdtemp(prefix="brickagents-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def clean_runs():
    """Each test starts with no runs and an empty cache, so one test's recordings never answer another's."""
    from brickagents import db
    for table in ("cache", "events", "runs"):
        db.execute(f"DELETE FROM {table}")
    yield
