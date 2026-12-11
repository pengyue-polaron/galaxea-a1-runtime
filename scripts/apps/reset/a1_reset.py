#!/usr/bin/env python3
# ruff: noqa: E402
"""Host entrypoint for the shared A1-only reset."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from galaxea_a1_runtime.apps.reset.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
