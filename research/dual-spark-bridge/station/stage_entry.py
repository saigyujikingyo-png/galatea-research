"""Cedar's once-only docker exec client for a stage in an already resident header."""
import os
from pathlib import Path
import sys

bundle = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(bundle), str(bundle / "physical")]

from station.ipc import call
from station.context import Context


if __name__ == "__main__":
    call(os.environ, Context())
