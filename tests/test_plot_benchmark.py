from pathlib import Path

from g1_env.benchmark import BenchmarkResult
from g1_env.plot_benchmark import write_benchmark_svg, write_combined_svg


def test_benchmark_svg(tmp_path: Path):
    results = [
        BenchmarkResult("sync", 1, 100, 0.02, 5000.0),
        BenchmarkResult("subproc_vector", 4, 100, 0.01, 10000.0),
    ]
    p = write_benchmark_svg(tmp_path / "b.svg", results)
    assert p.is_file()
    assert "svg" in p.read_text(encoding="utf-8")


def test_combined_svg(tmp_path: Path):
    a = [BenchmarkResult("sync", 1, 10, 1.0, 10.0)]
    b = [BenchmarkResult("sync", 1, 10, 1.0, 12.0)]
    p = write_combined_svg(tmp_path / "c.svg", [("a", a), ("b", b)])
    assert p.stat().st_size > 50