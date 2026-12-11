#!/usr/bin/env python3
"""Operator entrypoint for reproducible LingBot inference setup."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from galaxea_a1_runtime.apps.lingbot.setup import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
