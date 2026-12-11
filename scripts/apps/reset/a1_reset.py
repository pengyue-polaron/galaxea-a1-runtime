#!/usr/bin/env python3
# ruff: noqa: E402
"""Reset A1 through the Robot service."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from galaxea_a1_runtime.apps.reset.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
