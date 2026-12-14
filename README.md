# Каркас Python / MuJoCo для Unitree G1 29 DOF

Первый локальный каркас сценария A: сцена G1 открывается пакетом `mujoco`, делается шаг физики, порядок суставов берётся из актуаторов модели `0..28`.

ROS 2, симулятор `unitree_mujoco`, DDS, Warp и обучение политики в этот каркас не входят. Расчёт идёт на CPU.

## Состав

| Пакет | Роль |
|---|---|
| `g1_assets` | `scene_29dof.xml`, `g1_29dof.xml`, 36 STL, `LICENSE`, `SOURCE.md` |
| `g1_device` | карта актуаторов модели, чтение `qpos`/`qvel`, запись `ctrl` |
| `g1_sim` | загрузка сцены, `mj_step`, CLI |

Ассеты скопированы из [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), коммит `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`. Исходные пути и проверка: `src/g1_assets/SOURCE.md`. Лицензия BSD 3-Clause: `src/g1_assets/LICENSE`. XML и meshes не менялись.

Индекс сустава — номер актуатора в скомпилированной сцене. Имя сустава — `*_joint`. Учебная карта блокнота (`FOOT_YAW`, `FOREARM_PITCH` и другой порядок) для этого каркаса не используется.

## Установка

Нужны Python 3.10+ и пакет `mujoco`. GPU не требуется.

```bash
cd /path/to/repo
python3 -m pip install -e ".[dev]"
```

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

После установки пакета можно вызывать `g1-sim --steps 10`.

Ожидаемые размеры скомпилированной сцены: `nq=36`, `nv=35`, `nu=29`. Свободное основание `floating_base_joint` в 29 актуаторов не входит.

## Проверка

```bash
python3 -m pytest tests/test_smoke.py
```

Тест компилирует `scene_29dof.xml` и делает один `mj_step`.
