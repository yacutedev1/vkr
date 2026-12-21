# Архитектура: среда исполнения и симуляции (один ПК, распределённый контур)

Тема ВКР: **разработка архитектуры среды исполнения и симуляции для интеллектуальных роботов**  
Платформа: **MuJoCo (CPU)** + опционально **MuJoCo MJX (JAX)**.  
Масштабирование на **одном компьютере**: несколько процессов workers, оркестратор jobs.

## Слои

| Пакет | Роль |
|--------|------|
| `g1_assets` | MJCF G1 29 DOF |
| `g1_device` | Порядок актуаторов 0..28 |
| `g1_task` | Контракт obs/action (`CONTRACT_VERSION`), задачи RL |
| `g1_sim` | Загрузка сцены, `mj_step`, опциональный MJX benchmark |
| `g1_env` | Headless `G1Env`, `SubprocVectorEnv`, сбор rollouts |
| `g1_train` | Learner (REINFORCE), `train_distributed`, rollouts NPZ |
| `g1_twin` | `RunLog`, replay, метрики, batch report, damping fit |
| `g1_orchestrate` | Job manifest JSON, локальный планировщик |
| `g1_deploy` | Контракт деплоя (stub / будущий ROS) |
| `g1_demo` | GUI и защита (не участвует в workers) |
| `ant_env` / `ant_train` | Учебный Ant + PPO |
| `ant_twin` | RunLog/replay для Ant |
| `sim_runtime` | Единый CLI: train, bench, job, report, twin |

## Поток данных (RL + Digital Twin)

```mermaid
flowchart LR
  O[g1_orchestrate] --> W1[sim worker]
  O --> W2[sim worker]
  W1 --> R[rollouts / RunLog NPZ]
  W2 --> R
  R --> L[g1_train learner]
  L --> C[checkpoint .npz]
  R --> T[g1_twin replay / report]
  C --> D[g1_deploy / g1_demo eval]
```

## Контракт

- Наблюдение: 73 dim (суставы + IMU + 5 ray samples).
- Действие: 29 dim (`ctrl`).
- Версия: `g1_task.CONTRACT_VERSION` (`g1_obs_v1`), пишется в `RunMeta`.

## CLI

```bash
# Бенчмарк throughput (sync vs N subprocess envs)
python -m g1_env.cli --steps 80 --envs 2,4

# Job: benchmark / distributed train / twin batch / mjx (если установлен jax)
python -m g1_orchestrate local --mode benchmark --workers 4 --out orchestrate_out

# Обучение с N workers на одном ПК
python -m g1_train --steps 200 --workers 4 --task stand_balance

# Пакетный twin-отчёт
python -m g1_orchestrate local --mode twin_batch --out twin_out
# (укажите twin_logs_dir в job.json)
```

## Ограничения MVP

- Оркестратор **локальный** (multiprocessing), не Kubernetes/SLURM — в ВКР как частный случай «облака на одной машине».
- GPU-физика: только через опциональный **MJX** (`pip install -e ".[mjx]"`); основной twin/replay остаётся на CPU MuJoCo.
- Алгоритм обучения: демонстрационный REINFORCE, не SOTA.