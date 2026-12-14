# Источник ассетов G1 29 DOF

Загрузка 2026-12-14. В каталог положены только файлы модели, без симулятора `unitree_mujoco`.

- Репозиторий: https://github.com/unitreerobotics/unitree_mujoco
- Ветка на момент проверки: `main`
- Коммит: `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`
- Дата коммита: 2026-09-07 16:21, Москва
- Лицензия: BSD 3-Clause, файл `LICENSE` в этом каталоге

Исходные пути в репозитории:

| Файл здесь | Путь в `unitree_mujoco` |
|---|---|
| `g1_29dof.xml` | `unitree_robots/g1/g1_29dof.xml` |
| `scene_29dof.xml` | `unitree_robots/g1/scene_29dof.xml` |
| `meshes/*.STL` | `unitree_robots/g1/meshes/` |
| `LICENSE` | `LICENSE` |
| `g1_joint_index_dds.md` | `unitree_robots/g1/g1_joint_index_dds.md` |

`g1_joint_index_dds.md` — справка порядка моторов. Физика её не читает.

Проверка состава: `scene_29dof.xml` подключает `g1_29dof.xml`; модель задаёт `meshdir="meshes"`; все 36 STL, на которые ссылается `g1_29dof.xml`, лежат в `meshes/` и не пустые. Пропущенных мешей нет.

Компиляция 2026-12-14: `mujoco` 4.1.0, `MjModel.from_xml_path` для `scene_29dof.xml` прошла без ошибки. `nq=36`, `nv=35`, `nu=29`, `nbody=31`. Файлы XML и meshes не менялись.

Не скачивались: `simulate/`, `simulate_python/`, `example/`, `terrain_tool/`, другие роботы, `g1_23dof.xml`, `scene.xml`, меши Dex3 и ограничений корпуса.
