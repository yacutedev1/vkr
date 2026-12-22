"""Лог обучения: CSV, TXT (для скачивания), SVG-кривая return."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class TrainLogger:
    out_dir: Path
    rows: list[dict[str, Any]] = field(default_factory=list)
    _txt_path: Path | None = field(default=None, init=False, repr=False)
    _txt_fh: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._txt_path = self.out_dir / "train_log.txt"
        self._txt_fh = self._txt_path.open("w", encoding="utf-8", newline="\n")
        started = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self._write_txt(
            f"Ant PPO train log\n"
            f"started={started}\n"
            f"out_dir={self.out_dir.resolve()}\n"
            f"{'=' * 60}\n"
            f"{'episode':>8}  {'update':>7}  {'length':>7}  {'return':>12}\n"
            f"{'-' * 60}\n"
        )

    def _write_txt(self, text: str) -> None:
        if self._txt_fh is None:
            return
        self._txt_fh.write(text)
        self._txt_fh.flush()

    def close(self) -> None:
        if self._txt_fh is not None:
            self._txt_fh.close()
            self._txt_fh = None

    def log_episode(self, *, update: int, episode: int, return_: float, length: int) -> None:
        row = {
            "update": int(update),
            "episode": int(episode),
            "return": float(return_),
            "length": int(length),
        }
        self.rows.append(row)
        self._write_txt(
            f"{row['episode']:8d}  {row['update']:7d}  {row['length']:7d}  {row['return']:12.4f}\n"
        )

    def log_scalar(self, *, update: int, key: str, value: float) -> None:
        self.rows.append({"update": int(update), "key": key, "value": float(value)})
        self._write_txt(f"# update={update} {key}={value:.6f}\n")

    def log_update(
        self,
        *,
        update: int,
        timesteps: int,
        total_timesteps: int,
        mean_ep_return: float,
        best_return: float,
        episodes: int,
    ) -> None:
        pct = 100.0 * timesteps / max(1, total_timesteps)
        self._write_txt(
            f"# UPDATE {update}: steps={timesteps}/{total_timesteps} ({pct:.1f}%) "
            f"episodes={episodes} mean_return={mean_ep_return:.3f} best={best_return:.3f}\n"
        )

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
        finished = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        last = ep_rows[-1]["return"] if ep_rows else None
        best = max((r["return"] for r in ep_rows), default=None)
        mean_len = (
            sum(int(r["length"]) for r in ep_rows) / len(ep_rows) if ep_rows else None
        )
        summary = {
            "kind": "ant_train.summary",
            "finished": finished,
            "episodes": len(ep_rows),
            "last_return": last,
            "max_return": best,
            "mean_episode_length": mean_len,
            "log_txt": str((self.out_dir / "train_log.txt").resolve()),
            "log_csv": str((self.out_dir / "train_log.csv").resolve()),
        }
        path = self.out_dir / "summary.json"
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        report = self.out_dir / "train_report.txt"
        lines = [
            "Ant PPO — отчёт обучения",
            f"finished={finished}",
            f"out_dir={self.out_dir.resolve()}",
            f"episodes={len(ep_rows)}",
            f"last_return={last}",
            f"max_return={best}",
            f"mean_episode_length={mean_len}",
            "",
            "Файлы для скачивания / просмотра:",
            f"  {self.out_dir / 'train_log.txt'}",
            f"  {self.out_dir / 'train_log.csv'}",
            f"  {self.out_dir / 'learning_curve.svg'}",
            f"  {self.out_dir / 'ant_ppo.pt'}",
            f"  {path}",
            "",
        ]
        if ep_rows:
            lines.append("Последние 20 эпизодов:")
            for r in ep_rows[-20:]:
                lines.append(
                    f"  ep={r['episode']:5d}  upd={r['update']:4d}  "
                    f"len={r['length']:4d}  return={r['return']:.4f}"
                )
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._write_txt(
            f"{'=' * 60}\n"
            f"finished={finished}\n"
            f"episodes={len(ep_rows)} last_return={last} max_return={best}\n"
            f"report={report.resolve()}\n"
        )
        self.close()
        return path

    @property
    def txt_path(self) -> Path:
        return self.out_dir / "train_log.txt"
