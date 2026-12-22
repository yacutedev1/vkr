"""Загрузка политики: .pt / .npz / .onnx / .py (act(obs) -> action)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from sim_runtime.catalog import get_robot

PolicyFn = Callable[[np.ndarray], np.ndarray]


def load_policy(path: Path | str, *, robot: str = "ant") -> PolicyFn:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    suf = p.suffix.lower()
    rid = robot.strip().lower()
    if suf == ".pt":
        if rid == "g1":
            return _load_g1_torch(p)
        if rid == "ant":
            return _load_ant_torch(p)
        return _load_loco_torch(p, robot=rid)
    if suf == ".npz":
        return _load_g1_npz(p)
    if suf == ".onnx":
        return _load_onnx(p)
    if suf == ".py":
        return _load_python_policy(p, robot=rid)
    raise ValueError(
        f"неподдерживаемый формат политики {suf!r}; ожидается .pt / .npz / .onnx / .py"
    )


def can_resume_ppo(path: Path | str) -> bool:
    return Path(path).suffix.lower() == ".pt"


def _clip_action(action: np.ndarray, *, robot: str) -> np.ndarray:
    spec = get_robot(robot)
    act = np.asarray(action, dtype=np.float32).reshape(-1)
    if act.size != spec.action_dim:
        raise ValueError(
            f"политика вернула act_dim={act.size}, у робота {robot} нужно {spec.action_dim}"
        )
    clip = float(spec.action_clip)
    return np.clip(act, -clip, clip).astype(np.float32)


def _load_python_policy(path: Path, *, robot: str) -> PolicyFn:
    """Загрузить .py с ``act(obs)`` или классом Policy с методом ``act``."""
    spec = get_robot(robot)
    module_name = f"sim_lab_user_policy_{path.stem}_{abs(hash(str(path.resolve()))) % 10_000_000}"
    mod_spec = importlib.util.spec_from_file_location(module_name, path)
    if mod_spec is None or mod_spec.loader is None:
        raise ValueError(f"не удалось загрузить Python-политику: {path}")
    module = importlib.util.module_from_spec(mod_spec)
    # Изолируем повторную загрузку одного пути.
    sys.modules[module_name] = module
    try:
        mod_spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001
        sys.modules.pop(module_name, None)
        raise ValueError(f"ошибка выполнения {path.name}: {exc}") from exc

    act_fn: Callable[..., Any] | None = None
    if callable(getattr(module, "act", None)):
        act_fn = module.act
    else:
        for attr_name in ("Policy", "POLICY", "policy"):
            obj = getattr(module, attr_name, None)
            if obj is None:
                continue
            candidate = obj() if isinstance(obj, type) else obj
            if callable(getattr(candidate, "act", None)):
                act_fn = candidate.act
                break
    if act_fn is None:
        raise ValueError(
            f"в {path.name} нет функции act(obs) или класса Policy с методом act"
        )

    def fn(obs: np.ndarray) -> np.ndarray:
        try:
            out = act_fn(np.asarray(obs, dtype=np.float32).reshape(-1))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"act() в {path.name} упал: {exc}") from exc
        return _clip_action(out, robot=robot)

    # Smoke: нулевое наблюдение.
    _ = fn(np.zeros(spec.observation_dim, dtype=np.float32))
    return fn


def _load_g1_torch(path: Path) -> PolicyFn:
    import torch

    from ant_train.ppo import ActorCritic
    from g1_task import ACTION_DIM, OBSERVATION_DIM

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
    hidden = int(data.get("hidden", 256))
    policy = ActorCritic(OBSERVATION_DIM, ACTION_DIM, hidden=hidden)
    policy.load_state_dict(data["policy"])
    policy.eval()

    def fn(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).reshape(-1)
            mean, _ = policy(o.unsqueeze(0))
            return np.clip(mean.squeeze(0).numpy(), -1.0, 1.0)

    return fn


def _load_loco_torch(path: Path, *, robot: str) -> PolicyFn:
    import torch

    from ant_train.ppo import ActorCritic
    from loco_env import get_loco_spec

    spec = get_loco_spec(robot)
    data = torch.load(path, map_location="cpu", weights_only=False)
    obs_dim = int(data.get("obs_dim", spec.observation_dim))
    act_dim = int(data.get("act_dim", spec.action_dim))
    hidden = int(data.get("hidden", 256))
    net = ActorCritic(obs_dim, act_dim, hidden=hidden)
    net.load_state_dict(data["policy"])
    net.eval()

    def fn(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).reshape(-1)
            mean, _ = net(o.unsqueeze(0))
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
