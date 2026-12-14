"""Дымовая проверка: сцена компилируется и делает один mj_step."""

import mujoco

from g1_assets import SCENE_XML
from g1_device import G1Device, assert_g1_29dof_map
from g1_sim import load_scene, step


def test_scene_compiles_and_steps():
    assert SCENE_XML.is_file()
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    assert model.nq == 36
    assert model.nv == 35
    assert model.nu == 29
    mujoco.mj_step(model, data)
    assert data.time > 0

    slots = assert_g1_29dof_map(model)
    assert [s.index for s in slots] == list(range(29))
    assert slots[0].actuator_name == "left_hip_pitch"
    assert slots[2].actuator_name == "left_hip_yaw"
    assert slots[12].actuator_name == "waist_yaw"
    assert slots[28].actuator_name == "right_wrist_yaw"

    device = G1Device(model)
    q = device.joint_qpos(data)
    dq = device.joint_qvel(data)
    assert q.shape == (29,)
    assert dq.shape == (29,)

    model2, data2 = load_scene()
    step(model2, data2, n=1)
    assert data2.time > 0
