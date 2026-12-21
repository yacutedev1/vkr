"""Сводный HTML-отчёт по артефактам проекта."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def build_index_html(
    *,
    out: Path,
    roots: list[Path] | None = None,
) -> Path:
    """Собрать ``reports/index.html`` со ссылками на SVG/JSON/checkpoints."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    search_roots = roots or [
        Path("thesis_out"),
        Path("ant_train_out"),
        Path("orchestrate_out_avoid"),
        Path("orchestrate_out"),
    ]

    entries: list[str] = []
    for root in search_roots:
        r = Path(root)
        if not r.is_dir():
            continue
        entries.append(f"<h2>{r.as_posix()}/</h2><ul>")
        for path in sorted(r.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".svg", ".json", ".npz", ".pt", ".csv", ".md"}:
                continue
            rel = path.as_posix()
            entries.append(f'<li><a href="../{rel}">{rel}</a> ({path.stat().st_size} B)</li>')
        entries.append("</ul>")

    generated = datetime.now(timezone.utc).isoformat()
    html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"/>
<title>G1/Ant Sim Runtime — отчёты</title>
<style>body{{font-family:Segoe UI,sans-serif;max-width:900px;margin:2rem auto;}}
a{{color:#06c}}</style></head><body>
<h1>Среда симуляции: артефакты</h1>
<p>Сгенерировано: {generated}</p>
{"".join(entries) if entries else "<p>Нет каталогов — запустите обучение или scripts/run_roadmap.ps1</p>"}
</body></html>
"""
    index = out / "index.html"
    index.write_text(html, encoding="utf-8")
    meta = {"generated_at": generated, "roots": [str(p) for p in search_roots]}
    (out / "index.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return index