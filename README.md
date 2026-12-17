# Каркас Python / MuJoCo для Unitree G1 29 DOF

Локальный каркас сценария A: сцена G1 открывается пакетом `mujoco`, делается шаг физики, порядок суставов берётся из актуаторов модели `0..28`. Есть цикл эпизода, журнал на диск (NPZ), CPU-replay, черновик контракта задачи и визуальное демо для защиты.

ROS 2, симулятор `unitree_mujoco`, DDS, Warp и обучение политики в этот каркас не входят. Расчёт идёт на CPU.

## Состав

| Пакет | Роль |
|---|---|
| `g1_assets` | `scene_29dof.xml`, `g1_29dof.xml`, 36 STL, `LICENSE`, `SOURCE.md` |
| `g1_device` | карта актуаторов модели, чтение `qpos`/`qvel`, запись `ctrl` |
| `g1_sim` | загрузка сцены, `mj_step`, цикл эпизода, CLI |
| `g1_twin` | `RunLog`, NPZ save/load, CPU-replay |
| `g1_task` | черновик контракта: суставы `0..28` + primary IMU; без награды MVP |
| `g1_demo` | GUI-демо: `mujoco.viewer` / панель, Start/Pause/Reset, Save/Replay NPZ |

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
python3 -m g1_sim.episode --replay --log /tmp/g1_run.npz --check
```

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

Раздать коллегам: заархивировать папку `dist\g1_demo` (+ опционально `Launch_G1_Demo.bat`), передать zip. **Обязательно распаковать** архив, затем запустить `g1_demo.exe` или ярлык — не открывать exe изнутри zip в проводнике (MuJoCo не увидит XML/meshes). Python / pip / venv не нужны. Размер бандла большой (~100+ MB) — нормально.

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
| Native viewer + панель | `python3 -m g1_demo` |
| Только viewer (клавиши) | `python3 -m g1_demo --no-panel` |
| Одно окно (кадр + кнопки) | `python3 -m g1_demo --mode embedded` |
| Offscreen PNG без дисплея | `python3 -m g1_demo --mode snapshot -o g1.png` |

В native-режиме: **Space** Start/Pause, **R** Reset, **S** Save NPZ, **L** Replay, **.** шаг, **C** continuous, **T** steps, **1/2** zeros/hold. Статус в панели: `nq`/`nv`/`nu`, `time`, policy, путь журнала.

CLI `g1_sim.episode` не менялся.

После установки пакета: `g1-sim --steps 10`, `g1-episode --steps 20 --log run.npz`, `g1-demo`.

Ожидаемые размеры скомпилированной сцены: `nq=36`, `nv=35`, `nu=29`. Свободное основание `floating_base_joint` в 29 актуаторов не входит.

Критерий конца эпизода — `max_steps` (награда не нужна). Политика по умолчанию — open-loop нули `ctrl`; `--policy hold` держит `ctrl` после reset.

Краткий пример журнала, диска и replay:

```python
from g1_sim import load_scene, run_episode
from g1_task import TaskContract
from g1_twin import load_run, replay_run, save_run, trajectories_close

model, data = load_scene()
contract = TaskContract(model)
log = run_episode(model, data, contract, max_steps=5, policy="zeros")
save_run("run.npz", log)
assert trajectories_close(log, replay_run(model, load_run("run.npz")))
```

Черновик наблюдения (`joint_qpos`/`joint_qvel` + `imu_quat`/`imu_gyro`/`imu_acc`) и действия (`ctrl` длины 29) — пакет `g1_task.TaskContract`. Награда и выбор MVP-задачи не входят.

## Проверка

```bash
python3 -m pytest tests/ -q
```

Тесты компилируют сцену, проверяют эпизод, NPZ round-trip, replay, контракт задачи и headless-часть `g1_demo` (контроллер + snapshot). GUI viewer в CI без дисплея не требуется.
