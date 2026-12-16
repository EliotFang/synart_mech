"""Portable subprocess entry for the packaged CPU physics bridge."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synart_mech.legacy_physics_backend import main

if __name__ == "__main__":
    raise SystemExit(main())
