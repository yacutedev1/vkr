# План развития проекта (среда симуляции + RL + twin + deploy)

Статус: **A–B в работе**, C–F по мере ВКР.

| Фаза | Цель | Статус |
|------|------|--------|
| **A** | Учебный RL: Ant, PPO, графики, viewer | ✅ базово |
| **B** | Единая точка входа, jobs, отчёты, CI | ✅ базово |
| **C** | G1: PPO/locomotion RL на том же learner API | ✅ базово |
| **D** | Twin для Ant + единый batch report | ✅ Ant twin smoke |
| **E** | Загрузка политики (onnx/npz/pt/py) в runtime | ✅ `policy_loader` + Python `act(obs)` |
| **F** | ROS/DDS deploy на железо | черновик `g1_deploy` |
| **G** | Sim Lab продукт: цикл робот→политика→обучение→итерации | ✅ продуктовый цикл |

---

## Фаза A — Ant (маленький робот, видно обучение)

- [x] `ant_env` + Gymnasium-style reward
- [x] PPO PyTorch, CSV + `learning_curve.svg`
- [x] Viewer: `live` / `best` / `--watch`
- [ ] Curriculum (скорость, шум, домен) — опционально
- [x] Запись RunLog для twin (`ant_twin`)

## Фаза B — Платформа на одном ПК

- [x] `g1_orchestrate` manifest (G1 benchmark, distributed REINFORCE)
- [x] `g1_env` vector env
- [x] Manifest `ant_ppo_train` + `ant_benchmark` + `roadmap_smoke`
- [x] CLI `python -m sim_runtime` (train/bench/job/report/twin)
- [x] `scripts/run_roadmap.ps1` — smoke всего каркаса
- [x] GitHub Actions: pytest (`.github/workflows/pytest.yml`)

## Фаза C — G1 + тот же пайплайн обучения

- [x] REINFORCE numpy, distributed workers
- [x] PPO torch на `g1_env` (`g1_train/ppo_g1.py`)
- [x] Загрузка `g1_ppo.pt` в `g1_demo` (`G1PpoPolicy`)
- [x] `sim-runtime eval/train` + job `g1_ppo_train`
- [ ] Domain randomization props в PPO rollout (avoid task)
- [ ] Долгое обучение locomotion / avoid на PPO

## Фаза D — Digital Twin (общий для роботов)

- [x] G1: RunLog, replay, RMSE, batch report
- [x] Ant: запись эпизода → NPZ → replay report
- [x] Единый `reports/index.html` (`sim_runtime report`)

## Фаза E — «Загрузка кода»

- [x] Черновик `DeployContract` (G1)
- [x] `PolicyLoader`: `.pt` / `.npz` / `.onnx` / `.py` (`act(obs)`)
- [x] Headless eval CLI: `sim-runtime eval --robot ant --policy ...`
- [x] Реестр моделей `sim_runtime/models.py` + UI «Модели» (скан / импорт / validate)
- [x] Resume PPO из готового `.pt` (`resume_from` в Ant/G1)
- [x] Примеры Python-политик в `models/` (`ant_zeros_policy.py`, `g1_hold_policy.py`)

## Фаза F — Исполнение на роботе

- [ ] ROS2 / Unitree transport (из `ros2_stub`)
- [ ] Watchdog + safe stop

## Фаза G — Sim Lab как продукт

- [x] Единое окно: обучение, G1 демо, twin, бенч, модели, справка
- [x] Пресет + сценарий «Защита», progress/ETA, блокировки busy
- [x] Packaging `packaging/sim_lab.spec` + `scripts/build_sim_lab_windows_exe.ps1`
- [x] Каталог роботов (`catalog.py`) — Ant, Hopper, Walker2d, HalfCheetah, G1
- [x] Простые loco-среды `loco_env` + PPO `loco_train` (как Ant)
- [x] Единый цикл: политика → обучение → графики (return / X / survival) → итерации
- [x] Галерея итераций: `runs/`, `best.pt` / `last.pt` / `iterations/`, сохранение в `models/`
- [x] Resume только по явному «Продолжить»; скан `sim_lab_*` + `runs/`
- [ ] CI artifact `sim_lab_windows_onedir` (по мере стабилизации размера бандла)
- [ ] Preview-кадр MuJoCo внутри Dear PyGui (опционально)

---

## Команды по фазам

```bash
# A
python -m ant_train --timesteps 100000 --envs 8 --out ant_train_out

# B
python -m sim_runtime job docs/jobs/roadmap_smoke.json
python -m sim_runtime report --out reports

# C (позже)
python -m sim_runtime train --robot g1 --algo ppo --workers 8

# D
python -m sim_runtime twin --robot ant --log ant_train_out/episode0.npz
```

Подробнее: `docs/architecture.md`, `docs/uniqueness.md`.