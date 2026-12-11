#!/usr/bin/env python3
# ruff: noqa: E402
"""Operator entrypoint for the LingBot end-effector bridge."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from galaxea_a1_runtime.apps.lingbot.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
