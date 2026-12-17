"""PyInstaller entry point for the G1 visual demo.

``multiprocessing.freeze_support()`` is required on Windows when the native
viewer spawns the dearpygui companion panel as a child process.
"""

from __future__ import annotations

import multiprocessing
import sys

from g1_demo.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
