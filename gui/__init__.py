"""PyQt6 front end of the Fenice: setup dialog + launcher for the C++ solver."""
import sys
from pathlib import Path

# The shared package of this checkout, ahead of an installed one (which may be another checkout's).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
