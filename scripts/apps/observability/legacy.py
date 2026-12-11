#!/usr/bin/env python3.12
"""Serve read-only Noetic telemetry over the local Unix socket."""

from galaxea_a1_runtime.apps.observability.legacy import main

if __name__ == "__main__":
    raise SystemExit(main())
