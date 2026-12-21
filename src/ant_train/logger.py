"""Лог обучения + SVG-кривая return."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrainLogger:
    out_dir: Path
    rows: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def log_episode(self, *, update: int, episode: int, return_: float, length: int) -> None:
        self.rows.append(
            {
                "update": int(update),
                "episode": int(episode),
                "return": float(return_),
                "length": int(length),
            }
        )

    def log_scalar(self, *, update: int, key: str, value: float) -> None:
        self.rows.append({"update": int(update), "key": key, "value": float(value)})

    def flush_csv(self) -> Path:
        path = self.out_dir / "train_log.csv"
        if not self.rows:
            return path
        keys = sorted({k for r in self.rows for k in r.keys()})
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
        return path

    def write_return_svg(self, path: Path | str | None = None) -> Path:
        from ant_train.plot_returns import write_return_curve_svg

        out = Path(path) if path else self.out_dir / "learning_curve.svg"
        episodes = [int(r["episode"]) for r in self.rows if "return" in r]
        returns = [float(r["return"]) for r in self.rows if "return" in r]
        return write_return_curve_svg(out, episodes, returns)

    def write_summary(self) -> Path:
        ep_rows = [r for r in self.rows if "return" in r]
        summary = {
            "kind": "ant_train.summary",
            "episodes": len(ep_rows),
            "last_return": ep_rows[-1]["return"] if ep_rows else None,
            "max_return": max((r["return"] for r in ep_rows), default=None),
        }
        path = self.out_dir / "summary.json"
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return path