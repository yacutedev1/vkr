"""Загрузка политики по расширению файла (задел фазы E)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

PolicyFn = Callable[[np.ndarray], np.ndarray]


def load_policy(path: Path | str, *, robot: str = "ant") -> PolicyFn:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    suf = p.suffix.lower()
    if suf == ".pt":
        if robot.strip().lower() == "g1":
            return _load_g1_torch(p)
        return _load_ant_torch(p)
    if suf == ".npz":
        return _load_g1_npz(p)
    if suf == ".onnx":
        return _load_onnx(p)
    raise ValueError(f"unsupported policy format {suf!r}")


def _load_g1_torch(path: Path) -> PolicyFn:
    import torch

    from g1_task import ACTION_DIM, OBSERVATION_DIM
    from ant_train.ppo import ActorCritic

    data = torch.load(path, map_location="cpu", weights_only=False)
    obs_dim = int(data.get("obs_dim", OBSERVATION_DIM))
    act_dim = int(data.get("act_dim", ACTION_DIM))
    hidden = int(data.get("hidden", 256))
    scale = float(data.get("action_scale", 10.0))
    net = ActorCritic(obs_dim, act_dim, hidden=hidden)
    net.load_state_dict(data["policy"])
    net.eval()

    def fn(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).reshape(-1)
            mean, _ = net(o.unsqueeze(0))
            return np.clip(mean.squeeze(0).numpy() * scale, -scale, scale)

    return fn


def _load_ant_torch(path: Path) -> PolicyFn:
    import torch

    from ant_env import ACTION_DIM, OBSERVATION_DIM
    from ant_train.ppo import ActorCritic

    data = torch.load(path, map_location="cpu", weights_only=False)
    policy = ActorCritic(OBSERVATION_DIM, ACTION_DIM, hidden=256)
    policy.load_state_dict(data["policy"])
    policy.eval()

    def fn(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).reshape(-1)
            mean, _ = policy(o.unsqueeze(0))
            return np.clip(mean.squeeze(0).numpy(), -1.0, 1.0)

    return fn


def _load_g1_npz(path: Path) -> PolicyFn:
    from g1_train.policy import MlpPolicy

    policy, _meta = MlpPolicy.load(path)

    def fn(obs: np.ndarray) -> np.ndarray:
        action, _, _ = policy.act(np.asarray(obs, dtype=float), deterministic=True)
        return action

    return fn


def _load_onnx(path: Path) -> PolicyFn:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    def fn(obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        out = sess.run(None, {inp: x})[0]
        return np.asarray(out, dtype=float).reshape(-1)

    return fn