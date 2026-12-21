"""Sim-камеры и панель сенсоров."""

from pathlib import Path

import numpy as np
import pytest

from g1_demo import DemoController
from g1_demo.props import compose_scene_xml, PropLayout
from g1_demo.sim_cameras import ONBOARD_FRONT, SCENE_OVERVIEW, list_model_cameras
from g1_demo.snapshot import _write_png


def test_compose_injects_sim_cameras():
    xml = compose_scene_xml(PropLayout())
    assert ONBOARD_FRONT in xml
    assert SCENE_OVERVIEW in xml
    assert "onboard_down" in xml


@pytest.mark.render
def test_load_has_cameras_and_preview():
    ctrl = DemoController()
    ctrl.load()
    assert ctrl.model is not None
    cams = list_model_cameras(ctrl.model)
    assert ONBOARD_FRONT in cams
    assert SCENE_OVERVIEW in cams
    assert ctrl.model.ncam >= 3

    st = ctrl.set_preview_camera(ONBOARD_FRONT)
    assert st.preview_camera == ONBOARD_FRONT
    rgb = ctrl.refresh_camera_preview(width=160, height=120)
    assert rgb is not None
    assert rgb.shape[0] == 120 and rgb.shape[1] == 160 and rgb.shape[2] == 3
    assert rgb.dtype == np.uint8

    ctrl.set_preview_camera(SCENE_OVERVIEW)
    rgb2 = ctrl.refresh_camera_preview(width=160, height=120)
    assert rgb2 is not None
    assert rgb2.shape == rgb.shape


def test_sensors_panel_has_imu_and_rays():
    ctrl = DemoController()
    ctrl.load()
    text = ctrl.sensors_panel_text()
    assert "IMU" in text or "imu" in text.lower() or "quat=" in text
    assert "rays=" in text
    assert "не USB" in text or "симуляц" in text.lower()
    st = ctrl.status()
    assert st.sensors_text
    assert ONBOARD_FRONT in st.camera_list or "бортовая" in st.camera_list


def test_preview_pause_flag():
    ctrl = DemoController()
    ctrl.load()
    ctrl.set_preview_paused(True)
    assert ctrl.preview_paused
    ctrl.set_preview_paused(False)
    assert not ctrl.preview_paused
