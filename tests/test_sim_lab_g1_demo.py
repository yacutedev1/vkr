"""Headless G1 demo commands used by Sim Lab (no viewer)."""

from pathlib import Path

from g1_demo import DemoController
from sim_runtime.g1_session import apply_g1_command, status_to_dict


def test_g1_stand_and_runlog(tmp_path: Path):
    log = tmp_path / "run.npz"
    ctrl = DemoController(log_path=log, mode="steps", steps_target=8)
    apply_g1_command(ctrl, {"cmd": "load"})
    apply_g1_command(ctrl, {"cmd": "set_task", "task": "stand_balance"})
    apply_g1_command(ctrl, {"cmd": "set_policy", "policy": "stand"})
    apply_g1_command(ctrl, {"cmd": "start"})
    for _ in range(20):
        if not ctrl.tick():
            break
    st = apply_g1_command(ctrl, {"cmd": "save_runlog", "path": str(log)})
    assert log.is_file()
    payload = status_to_dict(st)
    assert payload["loaded"] is True
    assert payload["steps_done"] > 0


def test_g1_props_apply():
    ctrl = DemoController()
    apply_g1_command(ctrl, {"cmd": "load"})
    apply_g1_command(ctrl, {"cmd": "add_prop", "prop_type": "box"})
    st = apply_g1_command(ctrl, {"cmd": "apply_props"})
    assert st.props_count >= 1
    apply_g1_command(ctrl, {"cmd": "set_goal", "x": 1.5, "y": 0.2})
    st2 = apply_g1_command(ctrl, {"cmd": "set_task", "task": "avoid_obstacles"})
    assert st2.task in ("avoid_obstacles", "none")


def test_g1_sim_speed_extended():
    ctrl = DemoController()
    apply_g1_command(ctrl, {"cmd": "load"})
    st = apply_g1_command(ctrl, {"cmd": "set_speed", "speed": 4.0})
    assert st.sim_speed == 4.0
    st2 = apply_g1_command(ctrl, {"cmd": "set_speed", "speed": 0.5})
    assert st2.sim_speed == 0.5


def test_g1_stand_survives_short_run():
    """Стойка (не zeros) должна жить дольше пары шагов."""
    ctrl = DemoController(mode="steps", steps_target=80)
    apply_g1_command(ctrl, {"cmd": "load"})
    apply_g1_command(ctrl, {"cmd": "set_task", "task": "stand_balance"})
    apply_g1_command(ctrl, {"cmd": "set_policy", "policy": "stand"})
    apply_g1_command(ctrl, {"cmd": "start"})
    for _ in range(60):
        if not ctrl.tick():
            break
    st = ctrl.status()
    assert st.steps_done >= 30
    assert st.episode_status in ("running", "max_steps", "fallen")
