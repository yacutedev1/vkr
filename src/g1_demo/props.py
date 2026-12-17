"""Объекты сцены (props): layout JSON → фрагмент MJCF → физика при reload модели."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import mujoco

from g1_assets import SCENE_XML
from g1_sim.sim import assert_not_inside_zip, is_frozen, load_scene_from_xml_string, _frozen_roots

PropType = Literal["box", "cylinder", "sphere"]

_ID_SAFE = re.compile(r"[^a-zA-Z0-9_]+")


def _safe_id(raw: str) -> str:
    cleaned = _ID_SAFE.sub("_", raw.strip()) or "prop"
    if cleaned[0].isdigit():
        cleaned = f"p_{cleaned}"
    return cleaned[:48]


def prop_body_name(prop_id: str) -> str:
    return f"prop_{_safe_id(prop_id)}"


def prop_mocap_id(model: mujoco.MjModel, prop_id: str) -> int | None:
    """Индекс ``data.mocap_pos`` для props-body, либо ``None`` если нет mocap."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prop_body_name(prop_id))
    if bid < 0:
        return None
    mid = int(model.body_mocapid[bid])
    return mid if mid >= 0 else None


def yaw_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    """Кватернион MuJoCo (wxyz) для поворота вокруг Z."""
    half = math.radians(float(yaw_deg)) * 0.5
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def yaw_deg_from_quat_wxyz(quat: tuple[float, float, float, float] | list[float]) -> float:
    w, x, y, z = (float(q) for q in quat)
    # yaw from wxyz around Z (x≈y≈0 для нашего props)
    return math.degrees(2.0 * math.atan2(z, w))


@dataclass
class Prop:
    """Один объект в сцене (mocap body + geom с контактами — live-drag без reload)."""

    id: str
    type: PropType = "box"
    pos: tuple[float, float, float] = (1.0, 0.0, 0.25)
    # box: half-extents; cylinder: (radius, halfheight, _); sphere: (radius, _, _)
    size: tuple[float, float, float] = (0.25, 0.25, 0.25)
    yaw_deg: float = 0.0
    rgba: tuple[float, float, float, float] = (0.85, 0.35, 0.2, 1.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _safe_id(self.id))
        if self.type not in ("box", "cylinder", "sphere"):
            raise ValueError(f"unknown prop type {self.type!r}")
        pos = tuple(float(x) for x in self.pos)
        size = tuple(float(x) for x in self.size)
        rgba = tuple(float(x) for x in self.rgba)
        if len(pos) != 3 or len(size) != 3 or len(rgba) != 4:
            raise ValueError("pos/size/rgba must have lengths 3/3/4")
        object.__setattr__(self, "pos", pos)  # type: ignore[arg-type]
        object.__setattr__(self, "size", size)  # type: ignore[arg-type]
        object.__setattr__(self, "rgba", rgba)  # type: ignore[arg-type]
        object.__setattr__(self, "yaw_deg", float(self.yaw_deg))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Prop:
        return cls(
            id=str(raw["id"]),
            type=raw.get("type", "box"),  # type: ignore[arg-type]
            pos=tuple(raw.get("pos", (1.0, 0.0, 0.25))),  # type: ignore[arg-type]
            size=tuple(raw.get("size", (0.25, 0.25, 0.25))),  # type: ignore[arg-type]
            yaw_deg=float(raw.get("yaw_deg", 0.0)),
            rgba=tuple(raw.get("rgba", (0.85, 0.35, 0.2, 1.0))),  # type: ignore[arg-type]
        )

    def to_mjcf(self) -> str:
        name = f"prop_{self.id}"
        rgba = " ".join(f"{c:.4f}" for c in self.rgba)
        pos = " ".join(f"{c:.6f}" for c in self.pos)
        yaw = f"{self.yaw_deg:.4f}"
        if self.type == "box":
            size = " ".join(f"{max(c, 1e-4):.6f}" for c in self.size)
            geom = (
                f'<geom name="{name}_geom" type="box" size="{size}" '
                f'rgba="{rgba}" contype="1" conaffinity="1"/>'
            )
        elif self.type == "cylinder":
            r = max(self.size[0], 1e-4)
            hh = max(self.size[1], 1e-4)
            geom = (
                f'<geom name="{name}_geom" type="cylinder" size="{r:.6f} {hh:.6f}" '
                f'rgba="{rgba}" contype="1" conaffinity="1"/>'
            )
        else:
            r = max(self.size[0], 1e-4)
            geom = (
                f'<geom name="{name}_geom" type="sphere" size="{r:.6f}" '
                f'rgba="{rgba}" contype="1" conaffinity="1"/>'
            )
        # mocap=true: native viewer и demo могут двигать объект без пересборки MJCF.
        return (
            f'    <body name="{name}" mocap="true" pos="{pos}" euler="0 0 {yaw}">\n'
            f"      {geom}\n"
            f"    </body>"
        )


@dataclass
class PropLayout:
    """Набор объектов; пустой layout = исходная сцена без props."""

    version: int = 1
    props: list[Prop] = field(default_factory=list)

    def copy(self) -> PropLayout:
        return PropLayout(
            version=self.version,
            props=[Prop.from_dict(p.to_dict()) for p in self.props],
        )

    def summary(self) -> str:
        if not self.props:
            return "объекты: нет"
        parts = [f"{p.id}:{p.type}" for p in self.props]
        return f"объекты ({len(self.props)}): " + ", ".join(parts)

    def get(self, prop_id: str) -> Prop | None:
        for p in self.props:
            if p.id == prop_id:
                return p
        return None

    def add(self, prop: Prop) -> Prop:
        if self.get(prop.id) is not None:
            raise ValueError(f"prop id already exists: {prop.id}")
        self.props.append(prop)
        return prop

    def remove(self, prop_id: str) -> bool:
        before = len(self.props)
        self.props = [p for p in self.props if p.id != prop_id]
        return len(self.props) < before

    def next_id(self, prefix: str) -> str:
        base = _safe_id(prefix)
        n = 1
        while self.get(f"{base}_{n}") is not None:
            n += 1
        return f"{base}_{n}"

    def to_mjcf_fragment(self) -> str:
        if not self.props:
            return ""
        lines = ["    <!-- g1_demo props (physics geoms) -->"]
        lines.extend(p.to_mjcf() for p in self.props)
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "props": [p.to_dict() for p in self.props]}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PropLayout:
        props = [Prop.from_dict(p) for p in raw.get("props", [])]
        return cls(version=int(raw.get("version", 1)), props=props)


def save_layout(path: Path | str, layout: PropLayout) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(layout.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out


def load_layout(path: Path | str) -> PropLayout:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("props layout must be a JSON object")
    return PropLayout.from_dict(raw)


GOAL_MARKER_MJCF = (
    '    <!-- g1_demo goal waypoint (visual mocap, no collision) -->\n'
    '    <body name="goal_marker" mocap="true" pos="2 0 0.02">\n'
    '      <geom name="goal_marker_geom" type="cylinder" size="0.18 0.02" '
    'rgba="0.15 0.85 0.35 0.55" contype="0" conaffinity="0" group="1"/>\n'
    '      <geom name="goal_marker_pole" type="cylinder" size="0.02 0.25" '
    'pos="0 0 0.27" rgba="0.15 0.85 0.35 0.7" contype="0" conaffinity="0" group="1"/>\n'
    "    </body>\n"
)

GOAL_MARKER_BODY = "goal_marker"


def compose_scene_xml(
    layout: PropLayout,
    *,
    base_scene: Path | str | None = None,
    include_goal_marker: bool = True,
    include_sim_cameras: bool = True,
) -> str:
    """Вставить props (+ waypoint + sim-камеры) в базовую сцену."""
    from g1_demo.sim_cameras import inject_sim_cameras

    scene_path = Path(base_scene) if base_scene is not None else SCENE_XML
    xml = scene_path.read_text(encoding="utf-8")
    if include_sim_cameras:
        xml = inject_sim_cameras(xml)
    marker = "</worldbody>"
    if marker not in xml:
        raise ValueError(f"no </worldbody> in {scene_path}")
    parts: list[str] = []
    fragment = layout.to_mjcf_fragment()
    if fragment:
        parts.append(fragment)
    if include_goal_marker:
        parts.append(GOAL_MARKER_MJCF)
    if not parts:
        return xml
    return xml.replace(marker, "".join(parts) + "  " + marker, 1)


def load_scene_with_props(
    layout: PropLayout | None = None,
    *,
    base_scene: Path | str | None = None,
    include_goal_marker: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Собрать модель: база G1 + props + waypoint marker."""
    scene_path = Path(base_scene) if base_scene is not None else SCENE_XML
    assert_not_inside_zip(scene_path, *(_frozen_roots() if is_frozen() else []))
    if not scene_path.is_file():
        raise FileNotFoundError(f"Scene XML not found: {scene_path}")

    layout = layout or PropLayout()
    # Всегда через compose, чтобы был видимый goal_marker (даже без props).
    if not layout.props and not include_goal_marker:
        from g1_sim.sim import load_scene

        return load_scene(scene_path)

    xml = compose_scene_xml(
        layout, base_scene=scene_path, include_goal_marker=include_goal_marker
    )
    return load_scene_from_xml_string(xml, assets_dir=scene_path.parent)


def goal_mocap_id(model: mujoco.MjModel) -> int | None:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, GOAL_MARKER_BODY)
    if bid < 0:
        return None
    mid = int(model.body_mocapid[bid])
    return mid if mid >= 0 else None


def default_prop(prop_type: PropType, prop_id: str) -> Prop:
    if prop_type == "box":
        return Prop(id=prop_id, type="box", pos=(1.2, 0.0, 0.25), size=(0.25, 0.25, 0.25))
    if prop_type == "cylinder":
        return Prop(
            id=prop_id,
            type="cylinder",
            pos=(1.2, 0.6, 0.3),
            size=(0.2, 0.3, 0.0),
            rgba=(0.2, 0.55, 0.75, 1.0),
        )
    return Prop(
        id=prop_id,
        type="sphere",
        pos=(1.2, -0.6, 0.2),
        size=(0.2, 0.0, 0.0),
        rgba=(0.4, 0.75, 0.35, 1.0),
    )
