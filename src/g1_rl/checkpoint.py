"""Чекпоинт PyTorch политики + метаданные контракта."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from g1_rl.network import ActorCritic

CHECKPOINT_FORMAT = "g1_rl_ppo_v1"


def save_policy(
    path: str | Path,
    policy: ActorCritic,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "state_dict": policy.state_dict(),
        "hyper": {
            "obs_dim": policy.obs_dim,
            "act_dim": policy.act_dim,
            "action_scale": policy.action_scale,
            "hidden": int(policy.backbone[0].out_features),
        },
        "meta": meta or {},
    }
    torch.save(payload, out)
    sidecar = out.with_suffix(out.suffix + ".meta.json")
    sidecar.write_text(json.dumps(meta or {}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_policy(path: str | Path, *, map_location: str | torch.device = "cpu") -> tuple[ActorCritic, dict[str, Any]]:
    src = Path(path)
    payload = torch.load(src, map_location=map_location, weights_only=False)
    fmt = payload.get("format")
    if fmt != CHECKPOINT_FORMAT:
        raise ValueError(f"unknown checkpoint format {fmt!r}")
    hyper = payload["hyper"]
    policy = ActorCritic(
        int(hyper["obs_dim"]),
        int(hyper["act_dim"]),
        hidden=int(hyper.get("hidden", 128)),
        action_scale=float(hyper["action_scale"]),
    )
    policy.load_state_dict(payload["state_dict"])
    meta = dict(payload.get("meta", {}))
    meta["path"] = str(src)
    return policy, meta