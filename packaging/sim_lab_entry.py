"""PyInstaller entry: Sim Lab (Ant + G1 train / watch / demo).

``multiprocessing.freeze_support()`` — vector envs + G1 viewer Process.
"""

from __future__ import annotations

import multiprocessing
import re
import sys

_ZIP_PATH_RE = re.compile(r"\.zip(?:[/\\]|$)", re.IGNORECASE)
_ZIP_RUN_ERROR = (
    "Cannot run from inside a .zip archive.\n"
    "Extract the archive first, then run sim_lab.exe (or Launch_Sim_Lab.bat).\n"
    "Нельзя запускать изнутри архива .zip.\n"
    "Сначала распакуйте архив, затем запустите sim_lab.exe (или Launch_Sim_Lab.bat)."
)


def _reject_zip_launch() -> None:
    roots: list[str] = []
    if getattr(sys, "executable", None):
        roots.append(sys.executable)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(str(meipass))
    for path in roots:
        if path and _ZIP_PATH_RE.search(str(path)):
            raise RuntimeError(_ZIP_RUN_ERROR)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    # UTF-8 before any argparse help (CI Windows often uses cp1252).
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, OSError, ValueError):
            pass
    try:
        _reject_zip_launch()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2) from exc
    from sim_runtime.cli import main

    # Double-click / no args -> UI.
    if getattr(sys, "frozen", False) and len(sys.argv) == 1:
        sys.argv.append("ui")
    elif len(sys.argv) == 1:
        sys.argv.append("ui")
    raise SystemExit(main())
