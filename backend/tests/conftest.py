import os
import sys
import tempfile
from pathlib import Path

# every test run gets its own empty data folder: the owner's projects are never touched
os.environ["BRICKAGENTS_DATA"] = tempfile.mkdtemp(prefix="brickagents-test-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
