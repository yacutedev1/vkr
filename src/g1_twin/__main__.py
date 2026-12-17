"""``python -m g1_twin`` → тот же CLI, что ``python -m g1_twin.report``."""

from .report import main

if __name__ == "__main__":
    raise SystemExit(main())
