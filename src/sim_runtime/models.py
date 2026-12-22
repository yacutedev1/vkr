"""Реестр готовых моделей (.pt / .npz / .onnx / .py) для Sim Lab.

Сканирует ``models/``, ``runs/``, ``sim_lab_*``, бандл Unitree ONNX.
Позволяет подключать чекпоинт к дообучению, просмотру и G1-демо.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

RobotId = Literal["ant", "g1", "hopper", "walker2d", "half_cheetah", "any"]
ModelKind = Literal["ppo_pt", "reinforce_npz", "onnx", "python_policy", "unknown"]

# Корни поиска относительно cwd (и рядом с exe).
DEFAULT_SCAN_ROOTS: tuple[str, ...] = (
    "models",
    "runs",
    "sim_lab_ant",
    "sim_lab_hopper",
    "sim_lab_walker2d",
    "sim_lab_half_cheetah",
    "sim_lab_g1",
    "sim_lab_ant_defense",
    "sim_lab_g1_defense",
    "sim_lab_g1_demo",
    "ant_train_out",
    "ant_train_defense",
    "g1_train_out",
    "orchestrate_out_avoid",
)

_SUFFIX_KIND: dict[str, ModelKind] = {
    ".pt": "ppo_pt",
    ".npz": "reinforce_npz",
    ".onnx": "onnx",
    ".py": "python_policy",
}


@dataclass(frozen=True)
class ModelEntry:
    id: str
    path: Path
    robot: RobotId
    kind: ModelKind
    label: str
    task: str | None = None
    source: str = "scan"
    meta: dict[str, Any] = field(default_factory=dict)

    def display(self) -> str:
        kind_ru = {
            "ppo_pt": "PPO предобуч.",
            "reinforce_npz": "REINFORCE",
            "onnx": "ONNX предобуч. (демо)",
            "python_policy": "Python act(obs)",
            "unknown": "?",
        }.get(self.kind, self.kind)
        bits = [self.label, f"[{self.robot}]", kind_ru]
        if self.task:
            bits.append(str(self.task))
        if self.source == "bundled":
            bits.append("бандл")
        return " · ".join(bits)

    @property
    def can_resume(self) -> bool:
        return self.kind == "ppo_pt"


def library_dir(base: Path | None = None) -> Path:
    root = Path(base) if base is not None else Path.cwd()
    return root / "models"


def ensure_library(base: Path | None = None) -> Path:
    path = library_dir(base)
    path.mkdir(parents=True, exist_ok=True)
    readme = path / "README.md"
    if not readme.is_file():
        readme.write_text(
            "# Библиотека моделей Sim Lab\n\n"
            "Сюда копируйте готовые чекпоинты (`.pt`, `.npz`, `.onnx`) "
            "или Python-политики (`.py` с функцией `act(obs)`).\n"
            "Их можно выбрать во вкладке «Модели» и подключить к обучению / демо.\n"
            "PPO-дообучение возможно только из совместимого `.pt` того же робота.\n",
            encoding="utf-8",
        )
    return path


def _guess_robot(path: Path, kind: ModelKind) -> RobotId:
    name = path.name.lower()
    text = str(path).replace("\\", "/").lower()
    for rid in ("half_cheetah", "walker2d", "hopper", "ant", "g1"):
        if rid in name or f"/{rid}" in text or f"sim_lab_{rid}" in text or f"runs/{rid}" in text:
            return rid  # type: ignore[return-value]
    if "cheetah" in name or "cheetah" in text:
        return "half_cheetah"
    if "unitree" in text or "velocity" in text:
        return "g1"
    if kind == "onnx":
        return "g1"
    if kind == "reinforce_npz":
        return "g1"
    return "any"


def _discover_scan_roots(cwd: Path) -> list[Path]:
    """Статические корни + все ``sim_lab_*`` и ``runs/*``."""
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path) -> None:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            return
        seen.add(key)
        roots.append(path)

    for name in DEFAULT_SCAN_ROOTS:
        _add(cwd / name)
    for path in sorted(cwd.glob("sim_lab_*")):
        if path.is_dir():
            _add(path)
    runs = cwd / "runs"
    if runs.is_dir():
        _add(runs)
        for path in sorted(runs.iterdir()):
            if path.is_dir():
                _add(path)
    return roots


def _peek_pt_meta(path: Path) -> dict[str, Any]:
    try:
        import torch

        data = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(data, dict):
            return {}
        out: dict[str, Any] = {}
        for key in (
            "robot",
            "task",
            "obs_dim",
            "act_dim",
            "hidden",
            "action_scale",
            "best_return",
            "update",
        ):
            if key in data:
                out[key] = data[key]
        return out
    except Exception:
        return {}


def _make_entry(path: Path, *, source: str = "scan") -> ModelEntry | None:
    if not path.is_file():
        return None
    suf = path.suffix.lower()
    kind = _SUFFIX_KIND.get(suf)
    if kind is None:
        return None
    meta = _peek_pt_meta(path) if kind == "ppo_pt" else {}
    if kind == "python_policy":
        side = path.with_suffix(path.suffix + ".meta.json")
        if side.is_file():
            try:
                meta.update(json.loads(side.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
    robot: RobotId
    raw_robot = str(meta.get("robot") or "").strip().lower()
    if raw_robot in ("ant", "g1", "hopper", "walker2d", "half_cheetah"):
        robot = raw_robot  # type: ignore[assignment]
    else:
        robot = _guess_robot(path, kind)
    task = meta.get("task")
    if task is not None:
        task = str(task)
    rel = path.as_posix()
    entry_id = f"{robot}:{kind}:{rel}"
    label = path.name
    return ModelEntry(
        id=entry_id,
        path=path.resolve(),
        robot=robot,
        kind=kind,
        label=label,
        task=task,
        source=source,
        meta=meta,
    )


def _bundled_onnx() -> list[ModelEntry]:
    """Unitree ONNX из пакета g1_demo (если установлен)."""
    out: list[ModelEntry] = []
    try:
        import g1_demo

        root = Path(g1_demo.__file__).resolve().parent / "policies"
    except Exception:
        return out
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*.onnx")):
        entry = _make_entry(path, source="bundled")
        if entry is None:
            continue
        # Переопределяем label понятнее.
        parent = path.parent.parent.name if path.parent.name == "exported" else path.parent.name
        out.append(
            ModelEntry(
                id=entry.id,
                path=entry.path,
                robot="g1",
                kind="onnx",
                label=f"Unitree {parent}",
                task=parent,
                source="bundled",
                meta=entry.meta,
            )
        )
    return out


def scan_models(
    *,
    roots: list[Path | str] | None = None,
    base: Path | None = None,
    include_bundled: bool = True,
) -> list[ModelEntry]:
    """Собрать список моделей без дубликатов по resolved path."""
    cwd = Path(base) if base is not None else Path.cwd()
    ensure_library(cwd)
    search: list[Path] = []
    if roots is None:
        search.extend(_discover_scan_roots(cwd))
    else:
        search.extend(Path(r) if Path(r).is_absolute() else cwd / r for r in roots)

    found: dict[str, ModelEntry] = {}
    for root in search:
        if not root.exists():
            continue
        if root.is_file():
            entry = _make_entry(root)
            if entry is not None:
                found[str(entry.path)] = entry
            continue
        for suf in _SUFFIX_KIND:
            # .py только из models/; веса — rglob по корню прогона.
            if suf == ".py":
                if root.name != "models":
                    continue
                candidates = list(root.glob("*.py"))
            else:
                candidates = list(root.rglob(f"*{suf}"))
            for path in candidates:
                if any(
                    part.startswith(".") or part in ("__pycache__", "node_modules", ".venv", "venv")
                    for part in path.parts
                ):
                    continue
                entry = _make_entry(path)
                if entry is not None:
                    found[str(entry.path)] = entry

    if include_bundled:
        for entry in _bundled_onnx():
            found[str(entry.path)] = entry

    items = sorted(found.values(), key=lambda e: (e.robot, e.kind, e.label.lower()))
    return items


def filter_models(
    entries: list[ModelEntry],
    *,
    robot: RobotId | None = None,
    kinds: set[ModelKind] | None = None,
    for_train_resume: bool = False,
) -> list[ModelEntry]:
    out = entries
    if robot and robot != "any":
        out = [e for e in out if e.robot in (robot, "any")]
    if kinds is not None:
        out = [e for e in out if e.kind in kinds]
    if for_train_resume:
        # Дообучение: только PPO .pt того же семейства.
        out = [e for e in out if e.kind == "ppo_pt"]
    return out


def import_model(
    src: Path | str,
    *,
    dest_dir: Path | None = None,
    robot_hint: RobotId | None = None,
) -> ModelEntry:
    """Скопировать внешний файл в ``models/`` и вернуть запись."""
    src_path = Path(src)
    if not src_path.is_file():
        raise FileNotFoundError(src_path)
    kind = _SUFFIX_KIND.get(src_path.suffix.lower())
    if kind is None:
        raise ValueError(f"неподдерживаемый формат: {src_path.suffix}")
    dest_root = dest_dir or ensure_library()
    dest_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = dest_root / f"{src_path.stem}_{stamp}{src_path.suffix}"
    shutil.copy2(src_path, dest)
    entry = _make_entry(dest, source="import")
    if entry is None:
        raise RuntimeError(f"не удалось зарегистрировать {dest}")
    if robot_hint and robot_hint != "any":
        meta = dict(entry.meta)
        meta["robot_hint"] = robot_hint
        # sidecar json для подсказки робота
        side = dest.with_suffix(dest.suffix + ".meta.json")
        side.write_text(
            json.dumps({"robot": robot_hint, "imported_from": str(src_path)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        entry = ModelEntry(
            id=entry.id,
            path=entry.path,
            robot=robot_hint,
            kind=entry.kind,
            label=entry.label,
            task=entry.task,
            source="import",
            meta=meta,
        )
    return entry


def inspect_pt_checkpoint(path: Path | str) -> dict[str, Any]:
    """Определить робота и размерности по .pt (без загрузки в сеть)."""
    import torch

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    if p.suffix.lower() != ".pt":
        return {"path": str(p), "robot": "any", "kind": _SUFFIX_KIND.get(p.suffix.lower(), "unknown")}

    data = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "policy" not in data:
        raise ValueError(f"не PPO-чекпоинт (нет ключа policy): {p}")

    policy = data["policy"]
    obs_dim = data.get("obs_dim")
    act_dim = data.get("act_dim")
    if obs_dim is None and isinstance(policy, dict) and "actor.0.weight" in policy:
        obs_dim = int(policy["actor.0.weight"].shape[1])
    if act_dim is None and isinstance(policy, dict) and "log_std" in policy:
        act_dim = int(policy["log_std"].shape[0])
    elif act_dim is None and isinstance(policy, dict) and "actor.4.bias" in policy:
        act_dim = int(policy["actor.4.bias"].shape[0])

    robot = str(data.get("robot") or "").strip().lower()
    known = {"ant", "g1", "hopper", "walker2d", "half_cheetah"}
    if robot not in known:
        # Ant: 27/8, G1: 73/29, Hopper: 11/3, Walker/Cheetah: 17/6
        if obs_dim == 27 or act_dim == 8:
            robot = "ant"
        elif obs_dim == 73 or act_dim == 29:
            robot = "g1"
        elif act_dim == 3 or obs_dim == 11:
            robot = "hopper"
        elif act_dim == 6 and obs_dim == 17:
            robot = _guess_robot(p, "ppo_pt")
            if robot == "any":
                robot = "walker2d"
        else:
            robot = _guess_robot(p, "ppo_pt")

    return {
        "path": str(p.resolve()),
        "robot": robot,
        "obs_dim": int(obs_dim) if obs_dim is not None else None,
        "act_dim": int(act_dim) if act_dim is not None else None,
        "task": data.get("task"),
        "best_return": data.get("best_return"),
        "reward_version": data.get("reward_version"),
        "kind": "ppo_pt",
        "pretrained": True,
    }


def assert_resume_compatible(path: Path | str, robot: str) -> dict[str, Any]:
    """Бросить ValueError, если .pt не подходит роботу."""
    from sim_runtime.catalog import get_robot

    info = inspect_pt_checkpoint(path)
    want = robot.strip().lower()
    got = str(info.get("robot") or "any")
    if got not in ("any", want):
        raise ValueError(
            f"чекпоинт для робота «{got}» (obs={info.get('obs_dim')}, act={info.get('act_dim')}), "
            f"а выбран «{want}». Очистите «стартовая модель» или переключите робота. "
            f"Файл: {info.get('path')}"
        )
    try:
        spec = get_robot(want)
        want_act = spec.action_dim
        want_obs = spec.observation_dim
    except ValueError:
        want_act = None
        want_obs = None
    if want_act is not None and info.get("act_dim") not in (None, want_act):
        raise ValueError(
            f"это не {want}-модель (act={info.get('act_dim')}, нужен {want_act}). "
            f"Файл: {info.get('path')}"
        )
    if want_obs is not None and info.get("obs_dim") not in (None, want_obs):
        raise ValueError(
            f"это не {want}-модель (obs={info.get('obs_dim')}, нужен {want_obs}). "
            f"Файл: {info.get('path')}"
        )
    if want == "ant":
        from ant_env import REWARD_VERSION

        ver = str(info.get("reward_version") or "")
        if ver != REWARD_VERSION:
            raise ValueError(
                "старый Ant-чекпоинт несовместим с новой наградой "
                f"({ver or 'нет reward_version'} ≠ {REWARD_VERSION}). "
                "Очистите resume и обучите с нуля."
            )
    if want in ("hopper", "walker2d", "half_cheetah"):
        from loco_env import get_loco_spec

        need = get_loco_spec(want).reward_version
        ver = str(info.get("reward_version") or "")
        if ver and ver != need:
            raise ValueError(
                f"чекпоинт {want} с наградой {ver} ≠ {need}. Очистите resume."
            )
    return info


def validate_model(
    path: Path | str,
    *,
    robot: str = "ant",
    for_resume: bool = False,
) -> dict[str, Any]:
    """Проверить, что файл открывается как политика (без полного rollout).

    ``for_resume=True`` — жёсткая проверка совместимости PPO (.pt + reward_version).
    Иначе .pt с другой наградой можно смотреть, если размерности совпадают.
    """
    from sim_runtime.catalog import get_robot
    from sim_runtime.policy_loader import can_resume_ppo, load_policy

    p = Path(path)
    if not p.is_file():
        return {"ok": False, "path": str(p), "error": "файл не найден"}

    suf = p.suffix.lower()
    if for_resume:
        if not can_resume_ppo(p):
            return {
                "ok": False,
                "path": str(p),
                "error": (
                    f"{suf} нельзя использовать как PPO-resume. "
                    "Дообучение — только из совместимого .pt. "
                    "Этот файл можно «Смотреть» / оценить / демо."
                ),
                "can_watch": suf in (".pt", ".npz", ".onnx", ".py"),
                "can_resume": False,
            }
        try:
            assert_resume_compatible(p, robot)
        except ValueError as exc:
            return {
                "ok": False,
                "path": str(p),
                "error": str(exc),
                "can_watch": True,
                "can_resume": False,
            }

    try:
        policy = load_policy(p, robot=robot)
        spec = get_robot(robot)
        import numpy as np

        act = policy(np.zeros(spec.observation_dim, dtype=np.float32))
        return {
            "ok": True,
            "path": str(p.resolve()),
            "action_dim": int(np.asarray(act).size),
            "kind": _SUFFIX_KIND.get(suf, "unknown"),
            "can_resume": can_resume_ppo(p) and (not for_resume or True),
            "can_watch": True,
        }
    except Exception as exc:  # noqa: BLE001
        # .pt с чужой наградой: для просмотра попробуем обойти assert через raw load.
        if suf == ".pt" and not for_resume:
            try:
                info = inspect_pt_checkpoint(p)
                got = str(info.get("robot") or "any")
                if got not in ("any", robot.strip().lower()):
                    return {"ok": False, "path": str(p), "error": str(exc), "can_watch": False}
                policy = load_policy(p, robot=robot)
                spec = get_robot(robot)
                import numpy as np

                act = policy(np.zeros(spec.observation_dim, dtype=np.float32))
                return {
                    "ok": True,
                    "path": str(p.resolve()),
                    "action_dim": int(np.asarray(act).size),
                    "kind": "ppo_pt",
                    "can_resume": False,
                    "can_watch": True,
                    "warning": "чекпоинт смотрится, но PPO-resume недоступен (версия награды/робот)",
                }
            except Exception as exc2:  # noqa: BLE001
                return {"ok": False, "path": str(p), "error": str(exc2)}
        return {"ok": False, "path": str(p), "error": str(exc)}


def entries_to_json(entries: list[ModelEntry]) -> list[dict[str, Any]]:
    rows = []
    for e in entries:
        row = asdict(e)
        row["path"] = str(e.path)
        rows.append(row)
    return rows


def find_recent_runs(base: Path | None = None, limit: int = 20) -> list[Path]:
    """Папки прогонов с логами/чекпоинтами для истории в UI."""
    cwd = Path(base) if base is not None else Path.cwd()
    candidates: list[Path] = []
    patterns = (
        "sim_lab_*",
        "ant_train_*",
        "g1_train_*",
        "orchestrate_out*",
    )
    for pat in patterns:
        for path in cwd.glob(pat):
            if path.is_dir():
                candidates.append(path)
    runs = cwd / "runs"
    if runs.is_dir():
        for path in runs.iterdir():
            if path.is_dir():
                candidates.append(path)
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[:limit]


def explain_policy_role(path: Path | str, *, robot: str) -> str:
    """Короткое пояснение для статус-строки UI."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".pt":
        try:
            assert_resume_compatible(p, robot)
            return f".pt подходит для PPO-resume и просмотра ({robot})"
        except ValueError as exc:
            return f".pt: resume недоступен — {exc} Можно попробовать «Смотреть», если размерности совпадают."
    if suf == ".py":
        return ".py: просмотр / оценка / демо. PPO-resume из Python-кода нельзя — нужен .pt"
    if suf == ".onnx":
        return ".onnx: просмотр / G1-демо. PPO-resume нельзя"
    if suf == ".npz":
        return ".npz: просмотр / G1-демо (REINFORCE). PPO-resume нельзя"
    return f"формат {suf}: неизвестен"
