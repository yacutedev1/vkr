"""Векторная среда StandBalance на MuJoCo Warp."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from g1_bench.defaults import DEFAULT_WARP_NCONMAX, DEFAULT_WARP_NJMAX
from g1_sim import load_scene
from g1_task.reward_shaping import StandBalanceRewardConfig, reward_from_kinematics
from g1_task.stand_balance import (
    DEFAULT_ANG_VEL_SCALE,
    DEFAULT_FALL_HEIGHT,
    DEFAULT_FALL_UPRIGHT,
    DEFAULT_HEIGHT_SCALE,
    DEFAULT_TARGET_HEIGHT,
)
from g1_warp.indices import ContractIndices, build_contract_indices
from g1_warp.obs import build_observations, height_samples_from_rays


@dataclass(frozen=True)
class VecEnvConfig:
    nworld: int = 16
    max_episode_steps: int = 500
    njmax: int = DEFAULT_WARP_NJMAX
    nconmax: int = DEFAULT_WARP_NCONMAX
    fall_height: float = DEFAULT_FALL_HEIGHT
    fall_upright: float = DEFAULT_FALL_UPRIGHT
    target_height: float = DEFAULT_TARGET_HEIGHT
    ang_vel_scale: float = DEFAULT_ANG_VEL_SCALE
    height_scale: float = DEFAULT_HEIGHT_SCALE
    reset_joint_noise: float = 0.025
    seed: int = 0


class StandBalanceVecEnv:
    """Пакет миров Warp с контрактом obs=73, act=29."""

    def __init__(self, config: VecEnvConfig | None = None) -> None:
        self.cfg = config if config is not None else VecEnvConfig()
        if self.cfg.nworld < 1:
            raise ValueError("nworld must be >= 1")
        if self.cfg.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be >= 1")

        self._rng = np.random.default_rng(self.cfg.seed)
        self.mjm, self._mjd_template = load_scene()
        self.idx: ContractIndices = build_contract_indices(self.mjm)
        self._reward_cfg = StandBalanceRewardConfig(
            target_height=self.cfg.target_height,
            height_scale=self.cfg.height_scale,
            ang_vel_scale=self.cfg.ang_vel_scale,
        )
        self._joint_qpos_ref = np.array([self.mjm.qpos0[i] for i in self.idx.qpos_idx], dtype=np.float64)

        if not wp.is_cuda_available():
            raise RuntimeError("StandBalanceVecEnv requires CUDA for MuJoCo Warp")

        self.device = wp.get_device("cuda:0")
        self._scoped: wp.ScopedDevice | None = None
        self.m: mjw.Model | None = None
        self.d: mjw.Data | None = None
        self._enter_warp()

        self._ep_step = np.zeros(self.cfg.nworld, dtype=np.int32)
        self._ep_return = np.zeros(self.cfg.nworld, dtype=np.float64)
        self._obs = np.zeros((self.cfg.nworld, self.idx.observation_dim), dtype=np.float64)

    def _enter_warp(self) -> None:
        self._scoped = wp.ScopedDevice(self.device)
        self._scoped.__enter__()
        mujoco.mj_resetData(self.mjm, self._mjd_template)
        self.m = mjw.put_model(self.mjm)
        self.d = mjw.put_data(
            self.mjm,
            self._mjd_template,
            nworld=self.cfg.nworld,
            njmax=self.cfg.njmax,
            nconmax=self.cfg.nconmax,
        )
        mjw.forward(self.m, self.d)

    def close(self) -> None:
        if self._scoped is not None:
            self._scoped.__exit__(None, None, None)
            self._scoped = None

    def __enter__(self) -> StandBalanceVecEnv:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def observation_dim(self) -> int:
        return self.idx.observation_dim

    @property
    def action_dim(self) -> int:
        return self.idx.action_dim

    @property
    def nworld(self) -> int:
        return self.cfg.nworld

    def _sync_physics_arrays(self) -> tuple[np.ndarray, ...]:
        assert self.d is not None
        qpos = self.d.qpos.numpy()
        qvel = self.d.qvel.numpy()
        sensordata = self.d.sensordata.numpy()
        xpos = self.d.xpos.numpy()
        xquat = self.d.xquat.numpy()
        return qpos, qvel, sensordata, xpos, xquat

    def _reward_done(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        xpos: np.ndarray,
        xquat: np.ndarray,
        ctrl: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        pelvis = self.idx.pelvis_body_id
        upright = 1.0 - 2.0 * (xquat[:, pelvis, 1] ** 2 + xquat[:, pelvis, 2] ** 2)
        height = xpos[:, pelvis, 2]
        adr = self.idx.base_ang_adr
        ang = qvel[:, adr : adr + 3]
        ang_norm = np.linalg.norm(ang, axis=1)
        joint_qpos = qpos[:, self.idx.qpos_idx]
        fallen = (height < self.cfg.fall_height) | (upright < self.cfg.fall_upright)
        reward = reward_from_kinematics(
            upright=upright,
            height=height,
            ang_vel_norm=ang_norm,
            fallen=fallen,
            ctrl=ctrl.astype(np.float64),
            joint_qpos=joint_qpos,
            joint_qpos_ref=self._joint_qpos_ref,
            cfg=self._reward_cfg,
        )

        timeout = self._ep_step >= self.cfg.max_episode_steps
        done = fallen | timeout
        return np.asarray(reward, dtype=np.float64), done

    def _apply_reset_noise(self, world_ids: np.ndarray | None) -> None:
        if self.cfg.reset_joint_noise <= 0:
            return
        assert self.d is not None
        qpos = self.d.qpos.numpy().copy()
        idx = self.idx.qpos_idx
        if world_ids is None:
            noise = self._rng.normal(0.0, self.cfg.reset_joint_noise, size=(self.cfg.nworld, idx.size))
            qpos[:, idx] += noise
        else:
            for wid in np.asarray(world_ids, dtype=np.int32):
                qpos[wid, idx] += self._rng.normal(0.0, self.cfg.reset_joint_noise, size=idx.size)
        self.d.qpos.assign(qpos.astype(np.float32))
        assert self.m is not None
        mjw.forward(self.m, self.d)

    def _obs_from_state(self) -> np.ndarray:
        assert self.m is not None and self.d is not None
        qpos, qvel, sensordata, xpos, xquat = self._sync_physics_arrays()
        heights = height_samples_from_rays(
            self.m,
            self.d,
            pelvis_id=self.idx.pelvis_body_id,
            xpos=xpos,
            xquat=xquat,
        )
        return build_observations(
            idx=self.idx,
            qpos=qpos,
            qvel=qvel,
            sensordata=sensordata,
            height_samples=heights,
        )

    def reset(self, *, world_ids: np.ndarray | None = None) -> np.ndarray:
        """Сброс всех миров или подмножества ``world_ids``."""
        assert self.m is not None and self.d is not None
        if world_ids is None:
            mjw.reset_data(self.m, self.d)
            self._ep_step[:] = 0
            self._ep_return[:] = 0.0
        else:
            mask = np.zeros(self.cfg.nworld, dtype=bool)
            mask[np.asarray(world_ids, dtype=np.int32)] = True
            mjw.reset_data(self.m, self.d, reset=wp.array(mask))
            self._ep_step[mask] = 0
            self._ep_return[mask] = 0.0
        self._apply_reset_noise(world_ids)
        self._obs = self._obs_from_state()
        return self._obs.copy()

    def step(self, ctrl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Шаг пакета. ``ctrl``: ``(nworld, 29)``."""
        assert self.m is not None and self.d is not None
        ctrl_arr = np.asarray(ctrl, dtype=np.float32)
        if ctrl_arr.shape != (self.cfg.nworld, self.idx.action_dim):
            raise ValueError(f"ctrl shape {ctrl_arr.shape} != ({self.cfg.nworld}, {self.idx.action_dim})")

        self.d.ctrl.assign(ctrl_arr)
        mjw.step(self.m, self.d)
        self._ep_step += 1

        qpos, qvel, sensordata, xpos, xquat = self._sync_physics_arrays()
        heights = height_samples_from_rays(
            self.m,
            self.d,
            pelvis_id=self.idx.pelvis_body_id,
            xpos=xpos,
            xquat=xquat,
        )
        self._obs = build_observations(
            idx=self.idx,
            qpos=qpos,
            qvel=qvel,
            sensordata=sensordata,
            height_samples=heights,
        )
        reward, done = self._reward_done(qpos, qvel, xpos, xquat, ctrl_arr)
        self._ep_return += reward

        completed_returns: list[float] = []
        if np.any(done):
            done_ids = np.nonzero(done)[0]
            completed_returns = [float(self._ep_return[i]) for i in done_ids]
            self.reset(world_ids=done_ids)

        info: dict[str, Any] = {
            "mean_reward": float(np.mean(reward)),
            "done_frac": float(np.mean(done)),
            "completed_episode_returns": completed_returns,
        }
        return self._obs.copy(), reward, done, info