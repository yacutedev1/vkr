"""PyInstaller entry: Ant PPO train / watch (MuJoCo viewer).

``multiprocessing.freeze_support()`` — для ``AntVectorEnv`` (--envs > 1) на Windows.
"""

from __future__ import annotations

import multiprocessing
import re
import sys

from ant_train.cli import main

_ZIP_PATH_RE = re.compile(r"\.zip(?:[/\\]|$)", re.IGNORECASE)
_ZIP_RUN_ERROR = (
    "Cannot run from inside a .zip archive.\n"
    "Extract the archive first, then run ant_train.exe (or Launch_Ant_Train.bat).\n"
    "Нельзя запускать изнутри архива .zip.\n"
    "Сначала распакуйте архив, затем запустите ant_train.exe (или Launch_Ant_Train.bat)."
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
    try:
        _reject_zip_launch()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2) from exc
    # Двойной клик по exe → панель управления (параметры / обучение / viewer).
    if getattr(sys, "frozen", False) and len(sys.argv) == 1:
        sys.argv.append("--panel")
    raise SystemExit(main())