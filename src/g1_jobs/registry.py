"""Минимальный реестр артефактов локальных заданий."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def register_artifact(artifacts_dir: Path, entry: dict[str, Any]) -> Path:
    path = artifacts_dir / "artifact_registry.json"
    doc: dict[str, Any]
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
    else:
        doc = {"kind": "g1_artifact_registry", "entries": []}
    row = dict(entry)
    row["registered_at"] = datetime.now(timezone.utc).isoformat()
    doc.setdefault("entries", []).append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path