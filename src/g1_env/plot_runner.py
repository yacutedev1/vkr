"""Сгенерировать SVG из benchmark JSON в каталоге thesis_out."""

from __future__ import annotations

import sys
from pathlib import Path

from .plot_benchmark import (
    load_benchmark_json,
    write_benchmark_svg,
    write_combined_svg,
)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    root = Path(args[0] if args else "thesis_out")
    root.mkdir(parents=True, exist_ok=True)

    stand_path = root / "benchmark_stand.json"
    avoid_path = root / "benchmark_avoid.json"
    series: list[tuple[str, list]] = []

    if stand_path.is_file():
        rs = load_benchmark_json(stand_path)
        write_benchmark_svg(
            root / "benchmark_stand.svg",
            rs,
            title="Throughput: stand_balance (steps/s)",
        )
        series.append(("stand_balance", rs))

    if avoid_path.is_file():
        rs = load_benchmark_json(avoid_path)
        write_benchmark_svg(
            root / "benchmark_avoid.svg",
            rs,
            title="Throughput: avoid_obstacles + props DR (steps/s)",
        )
        series.append(("avoid_obstacles", rs))

    if len(series) >= 2:
        write_combined_svg(root / "benchmark_combined.svg", series)

    print(f"plots written under {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())