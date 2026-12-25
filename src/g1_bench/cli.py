"""CLI: паспорт среды, CPU baseline, Warp sweep, сверка физик."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from g1_bench.compare import write_compare
from g1_bench.cpu_baseline import CpuBenchConfig, write_cpu_baseline
from g1_bench.passport import collect_passport, write_passport
from g1_bench.warp_bench import WarpSweepConfig, parse_nworld_list, write_warp_sweep


def _artifact_dir(root: Path) -> Path:
    return root / "artifacts"


def cmd_passport(args: argparse.Namespace) -> int:
    path = Path(args.output)
    doc = write_passport(path, repo_root=Path(args.repo_root))
    print(json.dumps(doc, indent=2, ensure_ascii=False))
    return 0


def cmd_cpu(args: argparse.Namespace) -> int:
    passport = collect_passport(repo_root=Path(args.repo_root))
    cfg = CpuBenchConfig(
        warmup_steps=args.warmup,
        measure_steps=args.steps,
        mode=args.mode,
        seed=args.seed,
    )
    doc = write_cpu_baseline(Path(args.output), cfg, passport=passport)
    rate = doc["results"].get("steps_per_second") or doc["results"].get("env_steps_per_second")
    print(f"Wrote {args.output}")
    print(f"CPU {cfg.mode}: {rate:.1f} steps/s")
    return 0


def cmd_warp(args: argparse.Namespace) -> int:
    cfg = WarpSweepConfig(
        nworlds=parse_nworld_list(args.nworlds),
        nstep=args.nstep,
        njmax=args.njmax,
        nconmax=args.nconmax,
        stop_on_error=not args.continue_on_error,
    )
    doc = write_warp_sweep(Path(args.output), cfg)
    print(f"Wrote {args.output}")
    for point in doc["points"]:
        nworld = point["nworld"]
        if point["exit_code"] != 0:
            print(f"  nworld={nworld}: FAILED (exit {point['exit_code']})")
            if point.get("stderr_tail"):
                print(point["stderr_tail"][:500])
            continue
        sps = point["metrics"].get("steps_per_second", 0)
        mem = point["metrics"].get("total_memory", 0) / (1024**2)
        print(f"  nworld={nworld}: {sps:,.0f} steps/s, GPU mem ~{mem:.0f} MiB")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    doc = write_compare(
        Path(args.output),
        steps=args.steps,
        seed=args.seed,
        njmax=args.njmax,
        nconmax=args.nconmax,
    )
    m = doc["metrics"]
    print(f"Wrote {args.output}")
    print(f"qpos RMSE={m['qpos_rmse']:.3e}, max_abs={m['qpos_max_abs']:.3e}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    root = Path(args.repo_root)
    out_dir = _artifact_dir(root)
    passport_path = out_dir / "passport.json"
    write_passport(passport_path, repo_root=root)
    passport = json.loads(passport_path.read_text(encoding="utf-8"))

    cpu_cfg = CpuBenchConfig(
        warmup_steps=args.warmup,
        measure_steps=args.cpu_steps,
        mode="physics_only",
        seed=args.seed,
    )
    write_cpu_baseline(out_dir / "baseline_cpu.json", cpu_cfg, passport=passport)

    if not passport.get("mujoco_warp", {}).get("installed"):
        print("mujoco-warp not installed; skip warp/compare", file=sys.stderr)
        return 0

    write_compare(
        out_dir / "warp_cpu_compare.json",
        steps=args.compare_steps,
        seed=args.seed,
    )
    warp_cfg = WarpSweepConfig(
        nworlds=parse_nworld_list(args.nworlds),
        nstep=args.warp_nstep,
    )
    write_warp_sweep(out_dir / "warp_throughput.json", warp_cfg)
    print(f"Artifacts in {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g1-bench",
        description="Бенчмарки этапов 0–1: CPU baseline, MuJoCo Warp, сверка физик.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_repo_root(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--repo-root",
            type=str,
            default=".",
            help="корень репозитория для git и artifacts/",
        )

    p_pass = sub.add_parser("passport", help="паспорт среды")
    add_repo_root(p_pass)
    p_pass.add_argument("-o", "--output", default="artifacts/passport.json")
    p_pass.set_defaults(func=cmd_passport)

    p_cpu = sub.add_parser("cpu", help="CPU baseline MuJoCo")
    add_repo_root(p_cpu)
    p_cpu.add_argument("-o", "--output", default="artifacts/baseline_cpu.json")
    p_cpu.add_argument("--warmup", type=int, default=200)
    p_cpu.add_argument("--steps", type=int, default=2000)
    p_cpu.add_argument(
        "--mode",
        choices=("physics_only", "stand_balance_loop"),
        default="physics_only",
    )
    p_cpu.add_argument("--seed", type=int, default=0)
    p_cpu.set_defaults(func=cmd_cpu)

    p_warp = sub.add_parser("warp", help="Warp throughput sweep")
    add_repo_root(p_warp)
    p_warp.add_argument("-o", "--output", default="artifacts/warp_throughput.json")
    p_warp.add_argument("--nworlds", default="1,8,16,32,64,128")
    p_warp.add_argument("--nstep", type=int, default=200)
    p_warp.add_argument("--njmax", type=int, default=4096)
    p_warp.add_argument("--nconmax", type=int, default=512)
    p_warp.add_argument("--continue-on-error", action="store_true")
    p_warp.set_defaults(func=cmd_warp)

    p_cmp = sub.add_parser("compare", help="CPU vs Warp trajectories")
    add_repo_root(p_cmp)
    p_cmp.add_argument("-o", "--output", default="artifacts/warp_cpu_compare.json")
    p_cmp.add_argument("--steps", type=int, default=80)
    p_cmp.add_argument("--seed", type=int, default=0)
    p_cmp.add_argument("--njmax", type=int, default=4096)
    p_cmp.add_argument("--nconmax", type=int, default=512)
    p_cmp.set_defaults(func=cmd_compare)

    p_all = sub.add_parser("all", help="passport + cpu + compare + warp sweep")
    add_repo_root(p_all)
    p_all.add_argument("--warmup", type=int, default=100)
    p_all.add_argument("--cpu-steps", type=int, default=1000)
    p_all.add_argument("--compare-steps", type=int, default=60)
    p_all.add_argument("--warp-nstep", type=int, default=150)
    p_all.add_argument("--nworlds", default="1,8,16,32,64")
    p_all.add_argument("--seed", type=int, default=0)
    p_all.set_defaults(func=cmd_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())