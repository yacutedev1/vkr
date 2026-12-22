"""Галерея итераций прогона: last/best/снимки, сохранение в models/."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IterationEntry:
    path: Path
    kind: str  # best | last | snapshot | legacy
    update: int | None
    metric_name: str | None
    metric_value: float | None
    label: str
    mtime: float

    def display(self) -> str:
        return self.label


def runs_root(base: Path | None = None) -> Path:
    root = Path(base) if base is not None else Path.cwd()
    return root / "runs"


def ensure_runs_root(base: Path | None = None) -> Path:
    path = runs_root(base)
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_run_dir(robot: str, *, base: Path | None = None, stamp: str | None = None) -> Path:
    """Создать ``runs/<robot>_<timestamp>/`` для нового прогона."""
    rid = robot.strip().lower()
    ts = stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    path = ensure_runs_root(base) / f"{rid}_{ts}"
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "kind": "sim_lab.run",
        "robot": rid,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (path / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (path / "iterations").mkdir(exist_ok=True)
    return path


def iterations_dir(run_dir: Path | str) -> Path:
    path = Path(run_dir) / "iterations"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _parse_snapshot_name(name: str) -> tuple[int | None, str | None, float | None]:
    # iter_12_x12.4.pt  /  iter_5_surv0.80.pt  /  iter_3_ret120.pt
    m = re.match(
        r"iter_(\d+)_(?:x|surv|ret|m)(-?\d+(?:\.\d+)?)",
        name,
        flags=re.IGNORECASE,
    )
    if not m:
        m2 = re.match(r"iter_(\d+)", name, flags=re.IGNORECASE)
        if m2:
            return int(m2.group(1)), None, None
        return None, None, None
    update = int(m.group(1))
    value = float(m.group(2))
    lower = name.lower()
    if "_x" in lower:
        metric = "x_distance"
    elif "_surv" in lower:
        metric = "survival"
    elif "_ret" in lower:
        metric = "return"
    else:
        metric = "metric"
    return update, metric, value


def list_iterations(run_dir: Path | str) -> list[IterationEntry]:
    """Собрать best/last/снимки и legacy ant_ppo.pt / g1_ppo.pt."""
    root = Path(run_dir)
    if not root.is_dir():
        return []
    found: list[IterationEntry] = []
    seen: set[str] = set()

    def _add(path: Path, kind: str, update: int | None, metric: str | None, value: float | None, label: str) -> None:
        key = str(path.resolve())
        if key in seen or not path.is_file():
            return
        seen.add(key)
        found.append(
            IterationEntry(
                path=path.resolve(),
                kind=kind,
                update=update,
                metric_name=metric,
                metric_value=value,
                label=label,
                mtime=path.stat().st_mtime,
            )
        )

    for name, kind in (("best.pt", "best"), ("last.pt", "last")):
        p = root / name
        if p.is_file():
            _add(p, kind, None, None, None, f"{kind} · {name}")

    for stem in ("ant_ppo", "g1_ppo"):
        p = root / f"{stem}.pt"
        if p.is_file():
            _add(p, "legacy", None, None, None, f"best (legacy) · {p.name}")

    it_dir = root / "iterations"
    if it_dir.is_dir():
        for path in sorted(it_dir.glob("iter_*.pt")):
            update, metric, value = _parse_snapshot_name(path.stem)
            bits = [f"iter {update}" if update is not None else "iter"]
            if metric and value is not None:
                short = {"x_distance": "X", "survival": "surv", "return": "ret"}.get(metric, metric)
                bits.append(f"{short}={value:.2f}")
            bits.append(path.name)
            _add(path, "snapshot", update, metric, value, " · ".join(bits))

    found.sort(key=lambda e: (0 if e.kind == "best" else 1 if e.kind == "legacy" else 2 if e.kind == "last" else 3, -(e.update or -1), -e.mtime))
    return found


def snapshot_filename(*, update: int, metric_name: str, metric_value: float) -> str:
    if metric_name == "x_distance":
        tag = f"x{metric_value:.1f}"
    elif metric_name == "survival":
        tag = f"surv{metric_value:.2f}"
    else:
        tag = f"ret{metric_value:.0f}"
    safe = re.sub(r"[^\w.\-]+", "_", tag)
    return f"iter_{int(update)}_{safe}.pt"


def save_iteration_snapshot(
    run_dir: Path | str,
    source_ckpt: Path | str,
    *,
    update: int,
    metric_name: str,
    metric_value: float,
) -> Path | None:
    """Скопировать текущий best в ``iterations/iter_*.pt``."""
    src = Path(source_ckpt)
    if not src.is_file():
        return None
    dest = iterations_dir(run_dir) / snapshot_filename(
        update=update, metric_name=metric_name, metric_value=metric_value
    )
    shutil.copy2(src, dest)
    index = Path(run_dir) / "iterations" / "index.json"
    rows: list[dict[str, Any]] = []
    if index.is_file():
        try:
            rows = json.loads(index.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                rows = []
        except (OSError, json.JSONDecodeError):
            rows = []
    rows.append(
        {
            "path": str(dest.name),
            "update": int(update),
            "metric_name": metric_name,
            "metric_value": float(metric_value),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    index.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def mirror_best_and_last(
    run_dir: Path | str,
    *,
    best_src: Path | str | None = None,
    last_src: Path | str | None = None,
    legacy_name: str | None = None,
) -> None:
    """Поддержать best.pt / last.pt рядом с legacy ``ant_ppo.pt`` / ``g1_ppo.pt``."""
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    if best_src is not None:
        src = Path(best_src)
        if src.is_file():
            if src.resolve() != (root / "best.pt").resolve():
                shutil.copy2(src, root / "best.pt")
            if legacy_name:
                leg = root / legacy_name
                if src.resolve() != leg.resolve():
                    shutil.copy2(src, leg)
    if last_src is not None:
        src = Path(last_src)
        if src.is_file():
            if src.resolve() != (root / "last.pt").resolve():
                shutil.copy2(src, root / "last.pt")


def promote_iteration_to_library(
    src: Path | str,
    *,
    robot: str,
    dest_dir: Path | None = None,
    label: str | None = None,
) -> Path:
    """Скопировать итерацию в ``models/`` с понятным именем."""
    from sim_runtime.models import ensure_library

    src_path = Path(src)
    if not src_path.is_file():
        raise FileNotFoundError(src_path)
    lib = dest_dir or ensure_library()
    lib.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = label or src_path.stem
    safe = re.sub(r"[^\w.\-]+", "_", base)[:80]
    dest = lib / f"{robot}_{safe}_{stamp}{src_path.suffix or '.pt'}"
    shutil.copy2(src_path, dest)
    side = dest.with_suffix(dest.suffix + ".meta.json")
    side.write_text(
        json.dumps(
            {
                "robot": robot,
                "promoted_from": str(src_path.resolve()),
                "label": label or src_path.name,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dest


def iterations_to_json(entries: list[IterationEntry]) -> list[dict[str, Any]]:
    rows = []
    for e in entries:
        row = asdict(e)
        row["path"] = str(e.path)
        rows.append(row)
    return rows
