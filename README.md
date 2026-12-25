# Каркас Python / MuJoCo для Unitree G1 29 DOF

Локальный каркас сценария A: сцена G1 открывается пакетом `mujoco`, делается шаг физики, порядок суставов берётся из актуаторов модели `0..28`. Есть цикл эпизода, журнал на диск (NPZ), CPU-replay, MVP-задача удержания стойки, демонстрационный CPU-trainer политики и визуальное демо для защиты.

ROS 2, симулятор `unitree_mujoco`, DDS и Warp в этот каркас не входят. Расчёт и обучение идут на CPU (numpy MLP, без torch/GPU). Trainer — демонстрационный для ВКР, не SOTA.

## Состав

| Пакет | Роль |
|---|---|
| `g1_assets` | `scene_29dof.xml`, `g1_29dof.xml`, 36 STL, `LICENSE`, `SOURCE.md` |
| `g1_device` | карта актуаторов модели, чтение `qpos`/`qvel`, запись `ctrl` |
| `g1_sim` | загрузка сцены, `mj_step`, цикл эпизода, CLI |
| `g1_twin` | `RunLog`, NPZ save/load, CPU-replay, отчёт расхождения (RMSE / max abs), stub sysid |
| `g1_task` | контракт (суставы `0..28` + IMU) и MVP `StandBalance` (награда / падение) |
| `g1_train` | демо CPU-trainer: REINFORCE + baseline, numpy MLP, чекпоинт `.npz`; `--workers N` — distributed на одном ПК |
| `g1_env` | headless `G1Env`, `SubprocVectorEnv`, бенчмарк throughput, сбор rollouts для workers |
| `g1_orchestrate` | job manifest (JSON), локальный планировщик: benchmark / train / twin batch / MJX |
| `g1_demo` | GUI-демо: задача, политика (zeros/hold/mlp), reward/return/status, Save/Replay/Compare NPZ |

Подробная схема слоёв: `docs/architecture.md`.  
**Учебный RL (Ant):** `ant_env` + `ant_train` (PPO, PyTorch) — см. раздел ниже.

| Пакет | Роль |
|---|---|
| `ant_assets` | MJCF Ant (locomotion) |
| `ant_env` | среда «бежать вперёд», vector env |
| `ant_train` | компактный PPO, лог CSV, SVG кривая, MuJoCo viewer |

Ассеты скопированы из [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), коммит `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`. Исходные пути и проверка: `src/g1_assets/SOURCE.md`. Лицензия BSD 3-Clause: `src/g1_assets/LICENSE`. XML и meshes не менялись.

Индекс сустава — номер актуатора в скомпилированной сцене. Имя сустава — `*_joint`. Учебная карта блокнота (`FOOT_YAW`, `FOREARM_PITCH` и другой порядок) для этого каркаса не используется.

## Установка

Нужны Python 3.10+ и пакет `mujoco`. GPU не требуется.

```bash
cd /path/to/repo
python3 -m pip install -e ".[dev,demo]"
```

`demo` тянет `dearpygui` для панели кнопок. Без панели (только `mujoco.viewer` и клавиши): `pip install -e ".[dev]"`.

Без editable-установки:

```bash
python3 -m pip install -r requirements.txt
export PYTHONPATH=src
```

## Запуск

```bash
python3 -m g1_sim --steps 10
python3 -m g1_sim --steps 1 --print-map
```

Короткий эпизод с записью журнала и replay с диска:

```bash
python3 -m g1_sim.episode --steps 20 --log /tmp/g1_run.npz
python3 -m g1_sim.episode --steps 500 --task stand_balance --log /tmp/g1_stand.npz
python3 -m g1_sim.episode --replay --log /tmp/g1_run.npz --check
```

С `--check` печатается summary метрик расхождения (RMSE / max abs по qpos и суставным координатам).

### Цифровой двойник: отчёт recorded vs replay

Сравнить записанный `RunLog` с повторным прогоном тех же команд на CPU MuJoCo:

```bash
python3 -m g1_sim.episode --steps 20 --log /tmp/g1_run.npz
python3 -m g1_twin.report --log /tmp/g1_run.npz --out /tmp/report.json
# опционально текст / markdown:
python3 -m g1_twin.report --log /tmp/g1_run.npz --out /tmp/report.json \
  --text /tmp/report.txt --markdown /tmp/report.md
```

Эквивалент: `g1-twin-report --log /tmp/g1_run.npz -o /tmp/report.json`.

В `g1_demo`: кнопка **Compare replay** (клавиша **M**) или `replay_file(..., apply_now=True)` — в статусе summary `qpos_rmse` / `joint_qpos_max_abs` / `trajectories_close`. Полный sysid (ROS / `mujoco.sysid`) не входит; есть stub API `g1_twin.identify_parameters`.

### Визуальное демо (защита / показ)

#### Windows без Python (standalone exe)

Сборка **onedir** через PyInstaller (на машине сборщика нужен Python; у коллег — нет).

```bat
scripts\build_windows_exe.bat
```

Эквивалент:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows_exe.ps1
```

Результат:

| Путь | Назначение |
|---|---|
| `dist\g1_demo\g1_demo.exe` | сам демо-бинарник |
| `dist\g1_demo\_internal\` | MuJoCo DLL, плагины, MJCF/STL |
| `dist\Launch_G1_Demo.bat` | ярлык «рядом» — двойной клик |

Раздать коллегам: заархивировать папку `dist\g1_demo` (+ опционально `Launch_G1_Demo.bat`), передать zip. **Обязательно распаковать** архив, затем запустить `g1_demo.exe` или ярлык — не открывать exe изнутри zip в проводнике (MuJoCo не увидит XML/meshes). Python / pip / venv не нужны. Размер бандла большой (~100+ MB) — нормально. Каталог `dist/` в git не коммитится.

##### Скачать готовый zip (GitHub Releases)

Workflow `.github/workflows/build-windows-exe.yml` собирает Windows onedir на `windows-latest` (Python 3.11) при push в `main` / PR и по **Run workflow** (`workflow_dispatch`). Zip публикуются в **Releases**, не в Actions Artifacts (экономия квоты storage).

**Один релиз со всеми zip:** [windows-standalone-latest](https://github.com/yacutedev1/vkr/releases/tag/windows-standalone-latest) (Sim Lab + G1 Demo + Ant Train).

Отдельные теги-алиасы: [sim-lab-latest](https://github.com/yacutedev1/vkr/releases/tag/sim-lab-latest), [g1-demo-latest](https://github.com/yacutedev1/vkr/releases/tag/g1-demo-latest), [ant-train-latest](https://github.com/yacutedev1/vkr/releases/tag/ant-train-latest).

Скачайте zip, **распакуйте**, запустите `Launch_Sim_Lab.bat` / `Launch_G1_Demo.bat` / `Launch_Ant_Train.bat`.

Smoke после сборки:

```bat
dist\g1_demo\g1_demo.exe --mode snapshot -o dist\smoke.png
```

Подробности: `packaging/README.md`. Spec: `packaging/g1_demo.spec`. Сборку `.exe` нужно делать на Windows; Linux/mac дают ELF/Mach-O, не Windows PE.

#### Windows с установленным Python

Дважды кликнуть `scripts\run_g1_demo.bat` (или `scripts\run_g1_demo.ps1`). Скрипт найдёт Python, при первом запуске создаст `.venv` и поставит `.[demo]`. Нужен Python 3.10+ с Add to PATH.

#### Linux / macOS

```bash
python3 -m g1_demo
```

Эквивалент после установки: `g1-demo`.

| Режим | Команда |
|---|---|
| Native viewer + панель (UI на русском) | `python3 -m g1_demo` |
| Только viewer (клавиши) | `python3 -m g1_demo --no-panel` |
| Одно окно (кадр + кнопки) | `python3 -m g1_demo --mode embedded` |
| Offscreen PNG без дисплея | `python3 -m g1_demo --mode snapshot -o g1.png` |
| Воспроизводимый эксперимент | `python3 -m g1_demo --mode experiment --seed 0 --steps 200 --checkpoint policy.npz` |

В native-режиме панель на русском: **Перезапуск**, Старт/Пауза/Шаг, скорость 0.25×/1×/2×, пресеты камеры, слайдеры суставов, эксперимент, до/после политики, контракт obs/action/hz и индикатор падения. Клавиши: **Пробел** Старт/Пауза, **R** Перезапуск, **S** NPZ, **L** Replay, **M** Compare, **E** эксперимент, **F/G/H/J** камера, **-/= /0** скорость.

Черновик деплоя (без ROS): пакет `g1_deploy` — см. `src/g1_deploy/README.md`.

Объекты сцены (коробки/цилиндры/сферы) — секция **«Объекты сцены»** в панели: добавить → позиция/размер → **Применить к физике** (reload MJCF). Layout: `props_layout.json`.

Задача **обход** (`avoid_obstacles`): waypoint (goal_x/y), награда за прогресс к цели, штраф за контакт с props, конец — успех / падение / лимит шагов. В панели: «обход» + «Задать цель». Eval: `g1-demo --mode eval --task avoid_obstacles` или `g1-train --eval ckpt.npz --eval-task avoid_obstacles`.

**Стойка:** «стойка» включает политику `stand` (PD+assist) или автозагрузку MLP. `нули`/`hold` роняют G1 (~500 шагов) — ожидаемо для motor-актуаторов.

**Props вручную:** «Сдвиг ВКЛ» + стрелки (native) или drag по кадру (embedded) → «Применить к физике».

**Логи:** «Сохранить лог» / «Копировать лог».

После установки пакета: `g1-sim --steps 10`, `g1-episode --steps 20 --log run.npz`, `g1-train --steps 500`, `g1-demo --task stand_balance`.

Ожидаемые размеры скомпилированной сцены: `nq=36`, `nv=35`, `nu=29`. Свободное основание `floating_base_joint` в 29 актуаторов не входит.

### MVP: удержание стойки (`StandBalance`)

Наблюдение и действие как в `TaskContract`. Награда за шаг: upright (ось Z pelvis) + нормированная высота − штраф угловой скорости основания. Конец эпизода — падение (`height` / `upright` ниже порога) или `max_steps`. В демо: выбрать `stand_balance`, Start — в статусе видны `reward`, `return`, `status` (`running` / `fallen` / `max_steps`).

Критерий конца без задачи — только `max_steps`. Политика по умолчанию — open-loop нули `ctrl`; `--policy hold` держит `ctrl` после reset; `--checkpoint` загружает MLP из `g1_train`.

### Демо-обучение политики (`g1_train`)

Короткий on-policy **REINFORCE** с value-baseline на CPU MuJoCo и numpy MLP (без torch/Warp/GPU). Это учебный trainer для ВКР: smoke-прогон и показ загрузки в демо, **не** заявка на SOTA / стабильную стойку.

```bash
# короткий train → чекпоинт
python3 -m g1_train --steps 500 --out stand_balance_policy.npz

# оценка чекпоинта (один эпизод, печать return)
python3 -m g1_train --eval stand_balance_policy.npz --eval-steps 200

# демо: headless прогон под политикой
python3 -m g1_demo --mode eval --checkpoint stand_balance_policy.npz --task stand_balance --steps 200

# демо с GUI и загруженной политикой
python3 -m g1_demo --checkpoint stand_balance_policy.npz --task stand_balance
```

Эквивалент после установки: `g1-train --steps 500 -o stand_balance_policy.npz`.

Краткий пример журнала и MVP-метрики:

```python
from g1_sim import load_scene, run_episode
from g1_task import StandBalance, TaskContract
from g1_twin import load_run, replay_run, save_run, trajectories_close

model, data = load_scene()
contract = TaskContract(model)
result = run_episode(
    model, data, contract, max_steps=5, policy="zeros", task_name="none"
)
save_run("run.npz", result.run)
assert trajectories_close(result.run, replay_run(model, load_run("run.npz")))

task = StandBalance(model, contract=contract)
stand = run_episode(
    model, data, contract, max_steps=500, policy="zeros", task=task
)
print(stand.status, stand.episode_return, stand.steps)
```

## Ant: обучение ходьбе/бегу (PPO + графики + просмотр)

```bash
pip install -e ".[ppo]"

# только обучение + learning_curve.svg
python -m ant_train --timesteps 100000 --envs 8 --out ant_train_out

# live: текущая политика каждые 5 обновлений PPO (окно MuJoCo)
python -m ant_train --timesteps 80000 --view live --view-every 5

# best: лучший чекпоинт
python -m ant_train --timesteps 80000 --view best --view-every 10

# оба режима
python -m ant_train --view live,best --view-every 8

# только посмотреть сохранённую политику
python -m ant_train --watch ant_train_out/ant_ppo.pt

# панель управления (нужен dearpygui: pip install -e ".[demo,ppo]")
python -m ant_train --panel
```

#### Windows exe (без Python)

Сборка onedir с PyTorch (CPU) + MuJoCo — бандл больше, чем у G1 demo (~сотни MB):

```bat
scripts\build_ant_windows_exe.bat
```

Результат: `dist\ant_train\ant_train.exe`, `Launch_Ant_Train.bat`, `Run_Ant_Panel.bat`. **Распакуйте zip**. Двойной клик → **панель** (`--panel`): timesteps / lr / live viewer / стоп / смотреть чекпоинт. Без панели из консоли: `ant_train.exe --timesteps 20000 --view live --view-every 5`. В exe `--envs 1`. Spec: `packaging/ant_train.spec`.

Чем проект отличается от «голого» MuJoCo и Gymnasium: `docs/uniqueness.md`.

## Распределённый контур на одном компьютере (ВКР)

Несколько **sim workers** (отдельные процессы) + **learner** в главном процессе. Оркестрация — JSON job, без Kubernetes.

```bash
# throughput: одна среда vs 2/4 subprocess env
python3 -m g1_env.cli --steps 80 --envs 2,4

# job: бенчмарк / distributed train / пакетный twin
python3 -m g1_orchestrate write-manifest -o job.json --mode train_distributed
python3 -m g1_orchestrate local -m job.json

# обучение с 4 workers
python3 -m g1_train --steps 300 --workers 4 --task stand_balance -o policy_dist.npz
```

Опционально GPU-физика (MuJoCo MJX + JAX): `pip install -e ".[mjx]"`, затем  
`python3 -m g1_orchestrate local --mode mjx_benchmark --workers 4`.

Готовые job manifest: `docs/jobs/` (в т.ч. **avoid_obstacles + domain randomization**).  
Полный прогон для главы «эксперименты»:

```bash
powershell -ExecutionPolicy Bypass -File scripts/run_vkr_experiments.ps1
```

Артефакты: `thesis_out/*.json`, `*.svg`, чекпоинт в `orchestrate_out_avoid/`.

## Единый runtime (план проекта)

Полный план: **`docs/ROADMAP.md`**.

**Sim Lab** — готовый продукт в одном окне:

| Вкладка | Что делает |
|---------|------------|
| Обучение | Ant/G1 PPO, пресет и сценарий защиты, progress/ETA, live-кривая, resume с готовой модели |
| G1 демо | Стойка / обход / props / RunLog / загрузка `.pt` |
| Twin / Отчёты | Compare RunLog, HTML `reports/index.html` |
| Модели | Скан `.pt`/`.npz`/`.onnx`, импорт в `models/`, подключение к дообучению и демо |
| Бенч / Jobs | Throughput + orchestrate manifest |
| Справка | 3 шага для защиты, версии, настройки |

```bash
pip install -e ".[demo,ppo]"
python -m sim_runtime ui
# или
sim-runtime ui
```

Готовые модели: положите `.pt` / `.onnx` в `models/` или выберите «Импорт» во вкладке «Модели».

### Windows exe (один бандл)

Готовый zip после CI: [Releases → Windows Standalone](https://github.com/yacutedev1/vkr/releases/tag/windows-standalone-latest) (в т.ч. Sim Lab)  
файл `sim_lab_windows_onedir.zip` → распаковать → `Launch_Sim_Lab.bat`.

Локальная сборка:

```bat
scripts\build_sim_lab_windows_exe.bat
```

Роботы в Sim Lab: Ant, Hopper, Walker2d, HalfCheetah, G1. После распаковки: `Launch_Sim_Lab.bat` → «Обучение».

```bash
# smoke всего каркаса (Ant PPO + twin + G1 bench + HTML)
powershell -ExecutionPolicy Bypass -File scripts/run_roadmap.ps1

# или
python -m sim_runtime job docs/jobs/roadmap_smoke.json
python -m sim_runtime report --out reports

python -m sim_runtime train --robot ant --timesteps 50000 --out ant_train_out
python -m sim_runtime train --robot g1 --algo ppo --timesteps 8000 --envs 4 --out g1_train_out
python -m g1_train --ppo --steps 8000 --ppo-envs 4 -o g1_train_out/g1_ppo.pt
python -m sim_runtime eval --robot ant --policy ant_train_out/ant_ppo.pt --steps 500
python -m sim_runtime twin --robot ant --log roadmap_smoke_out/ant_twin/ant_smoke.npz
```

## Бенчмарки этапов 0–1 (CPU / Warp)

Пакет `g1_bench` пишет JSON в `artifacts/`:

```bash
pip install -e ".[dev,gpu]"
python -m g1_bench all --repo-root .
```

Отдельно: `g1-bench cpu`, `g1-bench warp`, `g1-bench compare`, `g1-bench passport`.

Для G1 на Warp нужны увеличенные буферы (`njmax=4096`, `nconmax=512`), иначе overflow NEFC на дефолтах. План ВКР G1+Warp: `docs/vkr-roadmap-g1.md`.

## RL (этап 2): Warp + PPO

```bash
pip install -e ".[dev,gpu,rl]"
python -m g1_rl train --steps 50000 --nworld 16 -o artifacts/ppo_stand_balance.pt
python -m g1_rl train-seeds --seeds 0,1,2 --steps 50000
python -m g1_rl eval-cpu artifacts/ppo_stand_balance_seed0.pt
python -m g1_rl gate artifacts/ppo_stand_balance_seed0.pt -o artifacts/gate_report.json
```

Пороги CPU-eval и ворот: `artifacts/stand_balance_gate_thresholds.json`.

Векторная среда: `g1_warp.StandBalanceVecEnv` (obs=73, act=29, без `xfrc`-assist).

## Деплой (этап 5, stub)

```bash
python -m g1_deploy contract
python -m g1_deploy run artifacts/ppo_stand_balance_seed2.pt -o artifacts/deploy_run.npz
```

Награда CPU/Warp синхронизирована через `g1_task.reward_shaping` (alive bonus, posture, штраф за `ctrl`).

## Проверка

```bash
python3 -m pytest tests/ -q
```

Тесты компилируют сцену, проверяют эпизод, NPZ round-trip, replay, отчёт расхождения twin, контракт задачи, короткий `g1_train` smoke и headless-часть `g1_demo` (контроллер + snapshot + загрузка политики). GUI viewer в CI без дисплея не требуется.
