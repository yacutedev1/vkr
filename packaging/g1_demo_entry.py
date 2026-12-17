"""PyInstaller entry point for the G1 visual demo.

``multiprocessing.freeze_support()`` is required on Windows when the native
viewer spawns the dearpygui companion panel as a child process.
"""

from __future__ import annotations

import multiprocessing
import sys

from g1_demo.cli import main
from g1_sim.sim import assert_not_inside_zip


def _reject_zip_launch() -> None:
    """Fail fast if the user double-clicked the exe inside an unextracted zip."""
    roots: list[str] = []
    if getattr(sys, "executable", None):
        roots.append(sys.executable)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(str(meipass))
    assert_not_inside_zip(*roots)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        _reject_zip_launch()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2) from exc
    raise SystemExit(main())
