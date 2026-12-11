#!/usr/bin/env python3
# ruff: noqa: E402
"""Operator entrypoint for the tracked A1 and SO leader reset."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from galaxea_a1_runtime.apps.teleop.reset import main


if __name__ == "__main__":
    raise SystemExit(main())
