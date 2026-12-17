# g1_deploy — черновик слоя деплоя

Пакет **не** требует ROS 2 и робота для повседневной работы. Ежедневный стек — Python + MuJoCo (`g1_demo` / `g1_train` / `g1_twin`).

## Зачем

Чтобы к защите ВКР был явный **sim-to-real контракт**: те же размерности наблюдения/действия и частота управления, что в `g1_task.TaskContract`, без подмены «на железе потом разберёмся».

| Поле | Значение (G1 29 DOF) |
|---|---|
| `observation_dim` | 73 (29 qpos + 29 qvel + 4 quat + 3 gyro + 3 acc + 5 ray samples) |
| `action_dim` | 29 (`ctrl` актуаторов 0..28) |
| `control_hz` | обычно `1 / model.opt.timestep` (часто ~500 Hz) |

## Модули

- `interface.DeployContract` — описание контракта + `describe()`
- `interface.DeployStub` — заглушка: нулевой obs, принимает action (для тестов/демо)
- `ros2_stub.Ros2UnitreeHgTransport` — черновик ROS 2 / `unitree_hg`; вызовы `NotImplementedError`, импорт без ROS безопасен

## Пример

```python
from g1_deploy import DeployContract, DeployStub
from g1_deploy.ros2_stub import Ros2UnitreeHgTransport

c = DeployContract()
print(c.describe())

stub = DeployStub(c)
obs = stub.read_observation()
assert obs.as_vector().shape == (c.observation_dim,)

# Будущий робот — только когда появится SDK:
# Ros2UnitreeHgTransport().connect()  # NotImplementedError
```

## Что дальше (не в этом PR)

1. Маппинг `Observation` ↔ LowState DDS / ROS msg.
2. Маппинг `Action.ctrl` ↔ LowCmd с тем же порядком суставов, что `g1_device.joint_map`.
3. Watchdog и безопасный stop без смены размерностей контракта.
