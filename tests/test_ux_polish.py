"""Стойка-assist, nudge props, логи."""

from pathlib import Path

from g1_demo import DemoController


def test_stand_policy_does_not_fall_quickly():
    ctrl = DemoController(mode="continuous", policy="zeros")
    ctrl.load()
    ctrl.set_task("stand_balance")
    assert ctrl.policy in ("stand", "mlp")
    ctrl.start()
    for _ in range(2000):
        if not ctrl.tick():
            break
    st = ctrl.status()
    assert st.episode_status != "fallen", (
        f"stand assist should hold ~2000 steps, got fallen at {st.steps_done}"
    )
    assert st.steps_done >= 1500
    assert st.upright > 0.5


def test_zeros_still_falls_for_open_loop_baseline():
    ctrl = DemoController(mode="steps", steps_target=5000, task="stand_balance", policy="zeros")
    ctrl.load()
    # Не вызываем set_task — оставляем zeros как в старом тесте.
    assert ctrl.policy == "zeros"
    ctrl.start()
    while ctrl.running:
        ctrl.tick()
    assert ctrl.episode_status == "fallen"


def test_nudge_prop_and_apply(tmp_path: Path):
    ctrl = DemoController()
    ctrl.load()
    ctrl.add_prop("box")
    x0 = ctrl.props_layout.props[0].pos[0]
    assert ctrl.props_dirty
    ctrl.apply_props()
    assert not ctrl.props_dirty
    # После apply поза пишется в mocap live — без dirty/reload.
    ctrl.nudge_prop(dx=0.1)
    assert abs(ctrl.props_layout.props[0].pos[0] - (x0 + 0.1)) < 1e-9
    assert not ctrl.props_dirty
    mid = None
    from g1_demo.props import prop_mocap_id

    mid = prop_mocap_id(ctrl.model, ctrl.props_layout.props[0].id)  # type: ignore[arg-type]
    assert mid is not None
    assert abs(float(ctrl.data.mocap_pos[mid, 0]) - (x0 + 0.1)) < 1e-6  # type: ignore[index]


def test_save_and_copy_log(tmp_path: Path):
    ctrl = DemoController()
    ctrl.load()
    ctrl.set_task("none")
    out = tmp_path / "ui.log"
    st = ctrl.save_log(out)
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    assert "g1_demo лог" in text
    assert st.last_log_path == str(out)
    ctrl.copy_log()
    assert "g1_demo лог" in ctrl._clipboard_text
