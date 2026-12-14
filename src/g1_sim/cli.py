"""CLI: загрузить сцену, сделать N шагов, напечатать nq, nv, nu."""

from __future__ import annotations

import argparse
import sys

from g1_device import G1Device, actuator_map

from .sim import load_scene, step


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g1-sim",
        description="Локальный прогон сцены G1 29 DOF в CPU MuJoCo.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1,
        help="число шагов mj_step (по умолчанию 1)",
    )
    parser.add_argument(
        "--print-map",
        action="store_true",
        help="напечатать порядок актуаторов 0..28 из модели",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.steps < 0:
        print("steps must be >= 0", file=sys.stderr)
        return 2

    model, data = load_scene()
    step(model, data, n=args.steps)

    print(f"nq={model.nq}")
    print(f"nv={model.nv}")
    print(f"nu={model.nu}")
    print(f"nbody={model.nbody}")
    print(f"steps={args.steps}")
    print(f"time={data.time}")

    if args.print_map:
        G1Device(model)
        for slot in actuator_map(model):
            print(f"{slot.index}\t{slot.actuator_name}\t{slot.joint_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
