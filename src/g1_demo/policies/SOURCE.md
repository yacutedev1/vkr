# Источник штатных ONNX-политик G1 29 DOF

Скачано 2026-12-18 для демо-локомоции (замена самодельного GotoAssist).
Каталог: `src/g1_demo/policies/` (не `g1_assets/` — иначе MuJoCo asset-map
ломается на дубликатах basename `deploy.yaml`).

## velocity (ходьба / стойка с cmd=0)

| | |
|---|---|
| Hugging Face | https://huggingface.co/kramp/unitree-g1-29dof-velocity-mjlab |
| Задача | `Unitree-G1-Flat` (velocity tracking) |
| Фреймворк | [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) + mjlab, PPO/RSL-RL |
| Файлы | `exported/policy.onnx`, `params/deploy.yaml` |
| Лицензия | Apache-2.0 (карточка модели) |
| Sim2sim | MuJoCo `unitree_mujoco` `g1/scene_29dof.xml`: 0.5 m/s cmd → ~0.41 m/s mean, 20 s upright |

Официальный `unitree_rl_gym` `deploy/pre_train/g1/motion.pt` — **12 DOF** (только ноги), для нашей 29dof-сцены не подходит.

## jumpingjacks (прыжки на месте / mimic)

| | |
|---|---|
| Hugging Face | https://huggingface.co/kramp/unitree-g1-29dof-jumpingjacks |
| Задача | `Unitree-G1-JumpingJacks` |
| Фреймворк | unitree_rl_mjlab + mjlab |
| Файлы | `exported/policy.onnx`, `params/deploy.yaml`, `params/motion.npz` |
| Лицензия | Apache-2.0 |

Отдельной «прыжок через препятствие / leap» политики в официальных `unitree_rl_gym` / `unitree_rl_lab` для G1 29dof нет; `JumpingJacks` — ближайший публичный jump-mimic под тот же deploy-контракт.

В UI демо кнопка называется **«разминка»** (не «прыжок»), чтобы не путать с вертикальным прыжком.

## Ограничения

- Нужен `onnxruntime` (опциональная зависимость `demo` / `locomotion`).
- Политики не переобучались в этом репозитории; только inference + PD.
