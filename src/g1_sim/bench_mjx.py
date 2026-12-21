"""Опциональный бенчмарк MuJoCo MJX (JAX); без jax — status unavailable."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from g1_sim import load_scene


def run_mjx_benchmark(*, steps: int = 200, batch_size: int = 1) -> dict[str, Any]:
    """Короткий прогон MJX batched step, если установлены jax и mujoco.mjx."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    batch_size = max(1, int(batch_size))

    try:
        import jax
        import mujoco
        from mujoco import mjx
    except ImportError as exc:
        return {
            "status": "unavailable",
            "reason": f"jax/mjx import failed: {exc}",
        }

    model, _ = load_scene()
    mx = mjx.put_model(model)
    rng = jax.random.PRNGKey(0)
    data = mjx.make_data(mx)
    data = jax.tree_util.tree_map(
        lambda x: jax.numpy.broadcast_to(x, (batch_size,) + x.shape),
        data,
    )

    def one_step(d):
        return mjx.step(mx, d)

    step_fn = jax.jit(jax.vmap(one_step))

    # warmup
    data = step_fn(data)
    data.block_until_ready()

    t0 = time.perf_counter()
    for _ in range(steps):
        data = step_fn(data)
    data.block_until_ready()
    wall = time.perf_counter() - t0
    total = steps * batch_size

    return {
        "status": "ok",
        "steps": steps,
        "batch_size": batch_size,
        "total_sim_steps": total,
        "wall_seconds": wall,
        "steps_per_second": total / wall if wall > 0 else 0.0,
        "backend": "mujoco.mjx",
        "jax_devices": [str(d) for d in jax.devices()],
    }


def write_mjx_benchmark_json(path: Path | str, result: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"kind": "g1_sim.mjx_benchmark", "version": 1, **result}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out