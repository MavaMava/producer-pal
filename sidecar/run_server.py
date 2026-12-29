#!/usr/bin/env python3
"""Resilient launcher for the LiveEar MCP server.

Explicitly adds `sidecar/src` to `sys.path` before importing `live_ear` so the
server starts cleanly even when macOS/iCloud marks `.venv` `.pth` files with
the `hidden` flag (which causes CPython's `site.py` to skip editable `.pth` files).
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from live_ear.server import main  # noqa: E402

if __name__ == "__main__":
    main()
