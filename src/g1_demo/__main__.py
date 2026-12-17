"""python -m g1_demo"""

from __future__ import annotations

import multiprocessing
import sys

from g1_demo.cli import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
