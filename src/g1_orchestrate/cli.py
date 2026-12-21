"""CLI ``g1-orchestrate`` — локальный оркестратор симуляций."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .local import run_job
from .manifest import JobManifest, load_manifest, save_manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="g1-orchestrate",
        description="Оркестрация симуляций на одном компьютере (manifest + N workers).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    local = sub.add_parser("local", help="выполнить job manifest")
    local.add_argument(
        "--manifest",
        "-m",
        type=Path,
        help="job.json (если нет — собирается из флагов)",
    )
    local.add_argument("--mode", default="benchmark")
    local.add_argument("--workers", type=int, default=4)
    local.add_argument("--out", type=Path, default=Path("orchestrate_out"))
    local.add_argument("--steps", type=int, default=80, help="benchmark / train budget")
    local.add_argument("--task", default="stand_balance")
    local.add_argument("--seed", type=int, default=0)

    write = sub.add_parser("write-manifest", help="сохранить пример manifest")
    write.add_argument("-o", "--out", type=Path, default=Path("job.json"))
    write.add_argument("--mode", default="benchmark")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "write-manifest":
        m = JobManifest(mode=args.mode, out_dir="orchestrate_out")
        save_manifest(args.out, m)
        print(f"wrote {args.out}")
        return 0

    if args.manifest is not None:
        manifest = load_manifest(args.manifest)
    else:
        mode = args.mode
        if mode not in (
            "benchmark",
            "rollout_smoke",
            "train_distributed",
            "twin_batch",
            "mjx_benchmark",
            "ant_ppo_train",
            "ant_benchmark",
            "ant_twin_smoke",
            "roadmap_smoke",
            "g1_ppo_train",
        ):
            print(f"unknown mode {mode!r}", file=sys.stderr)
            return 2
        manifest = JobManifest(
            mode=mode,  # type: ignore[arg-type]
            num_workers=max(1, args.workers),
            out_dir=str(args.out),
            benchmark_steps=args.steps,
            train_total_steps=args.steps,
            task=args.task,
            train_task=args.task,
            seed=args.seed,
        )

    result = run_job(manifest)
    print(f"mode={result.mode} wall={result.wall_seconds:.2f}s out={result.out_dir}")
    for k, v in result.summary.items():
        print(f"  {k}={v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())