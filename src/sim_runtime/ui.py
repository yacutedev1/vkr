"""Sim Lab: единое окно — обучение, G1-демо, twin, модели, бенч, настройки."""

from __future__ import annotations

import shutil
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from sim_runtime.catalog import get_robot, list_robot_ids, robot_combo_items, robot_id_from_label
from sim_runtime.g1_session import G1SessionHandle
from sim_runtime.eval_suite import compare_policies, write_experiment_card
from sim_runtime.iterations import (
    list_iterations,
    new_run_dir,
    promote_iteration_to_library,
)
from sim_runtime.lab import (
    APP_NAME,
    APP_VERSION,
    TrainRequest,
    build_reports,
    checkpoint_path,
    default_job_manifest_path,
    default_out_dir,
    defense_train_request,
    full_train_request,
    onnx_available,
    open_folder_os,
    open_path_os,
    product_info,
    quick_train_request,
    RELEASES_URL,
    SIM_LAB_RELEASE_URL,
    read_return_series,
    read_train_curves,
    resolve_watch_checkpoint,
    run_bench_quick,
    run_job_manifest,
    run_twin,
    train_robot,
    watch_robot,
    write_run_summary,
)
from sim_runtime.models import (
    ensure_library,
    explain_policy_role,
    filter_models,
    find_recent_runs,
    import_model,
    scan_models,
    validate_model,
)
from sim_runtime.settings import LabSettings, load_settings, save_settings

_CYRILLIC_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/tahoma.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
)

_ROBOT_LABELS = {"ant": "Ant (муравей)", "g1": "G1 (гуманоид)"}
_TASK_LABELS = {
    "stand_balance": "Стойка",
    "avoid_obstacles": "Обход препятствий",
    "none": "Нет",
}
_POLICY_LABELS = {
    "zeros": "Нули",
    "hold": "Удержание",
    "stand": "Стойка (assist)",
    "walk": "Ходьба ONNX",
    "goto": "Идти к цели",
    "mlp": "MLP / чекпоинт",
}


def _robot_display(robot: str) -> str:
    try:
        return get_robot(robot).display()
    except ValueError:
        return _ROBOT_LABELS.get(robot, robot)


def _bind_cyrillic_font(dpg: Any) -> None:
    for path in _CYRILLIC_FONT_CANDIDATES:
        if not path.is_file():
            continue
        with dpg.font_registry():
            with dpg.font(str(path), 16) as font:
                dpg.add_font_range_hint(dpg.mvFontRangeHint_Default)
                dpg.add_font_range_hint(dpg.mvFontRangeHint_Cyrillic)
                dpg.bind_font(font)
        return


def run_ui() -> int:
    try:
        import dearpygui.dearpygui as dpg
    except ImportError:
        print(
            "Нужен dearpygui: pip install dearpygui\n"
            "или: pip install -e \".[demo,ppo]\"",
            file=sys.stderr,
        )
        return 2
    try:
        import torch  # noqa: F401
    except ImportError:
        print("Нужен torch: pip install -e \".[ppo]\"", file=sys.stderr)
        return 2

    settings = load_settings()
    ensure_library()

    state: dict[str, Any] = {
        "busy": False,
        "busy_reason": "",
        "stop": False,
        "status": "Sim Lab готов. Вкладка «Справка» — с чего начать.",
        "g1": "G1 демо: нажмите «Открыть G1 viewer»",
        "twin": "Twin: укажите NPZ RunLog и нажмите «Сравнить»",
        "bench": "Бенчмарк / Jobs",
        "models_msg": "Модели: «Обновить список»",
        "eval": "Оценка: после обучения нажмите «Сравнить политики» или дождитесь автооценки.",
        "progress": 0.0,
        "eta": "",
        "curve": [],
        "curve_x": [],
        "curve_len": [],
        "train_t0": 0.0,
        "model_entries": [],
        "model_labels": ["(нет моделей — обновите список)"],
        "model_by_label": {},
        "run_labels": ["(нет прогонов)"],
        "run_by_label": {},
        "iter_labels": ["(нет итераций)"],
        "iter_by_label": {},
        "defense_step": "",
    }
    lock = threading.Lock()
    g1 = G1SessionHandle()
    ort_ok, ort_msg = onnx_available()

    def _set(key: str, text: str) -> None:
        with lock:
            state[key] = text

    def _set_status(text: str) -> None:
        _set("status", text)

    def _robot() -> str:
        raw = str(dpg.get_value("robot") or settings.last_robot or "ant")
        return robot_id_from_label(raw)

    def _robot_from_combo() -> str:
        return _robot()

    def _policy_path(*, check_resume: bool = False) -> Path | None:
        raw = str(dpg.get_value("resume_ckpt") or "").strip()
        if not raw:
            return None
        p = Path(raw)
        if not p.is_file():
            return None
        if check_resume:
            from sim_runtime.models import assert_resume_compatible
            from sim_runtime.policy_loader import can_resume_ppo

            if not can_resume_ppo(p):
                raise ValueError(
                    f"{p.suffix} нельзя как PPO-resume. Дообучение — только .pt. "
                    "Этот файл можно «Смотреть» / оценить."
                )
            assert_resume_compatible(p, _robot())
        return p

    def _read_int(tag: str, default: int) -> int:
        try:
            return int(float(dpg.get_value(tag)))
        except (TypeError, ValueError):
            return default

    def _read_float(tag: str, default: float) -> float:
        try:
            return float(dpg.get_value(tag))
        except (TypeError, ValueError):
            return default

    def _out_dir() -> Path:
        raw = str(dpg.get_value("out_dir") or "").strip()
        if raw:
            return Path(raw)
        return default_out_dir(_robot())  # type: ignore[arg-type]

    def _resume_path(*, check: bool = True) -> Path | None:
        """Только .pt для PPO-resume; иначе None (политика может быть для просмотра)."""
        p = _policy_path(check_resume=False)
        if p is None:
            return None
        if p.suffix.lower() != ".pt":
            if check:
                raise ValueError(
                    f"{p.suffix} нельзя как PPO-resume. Очистите поле или выберите .pt."
                )
            return None
        if check:
            from sim_runtime.models import assert_resume_compatible

            assert_resume_compatible(p, _robot())
        return p

    def _set_busy(busy: bool, reason: str = "") -> None:
        with lock:
            state["busy"] = busy
            state["busy_reason"] = reason
        _apply_busy_ui()

    def _apply_busy_ui() -> None:
        with lock:
            busy = bool(state["busy"])
            reason = str(state["busy_reason"] or "")
        for tag in (
            "btn_train",
            "btn_train_live",
            "btn_watch",
            "btn_defense",
            "btn_bench",
            "btn_job",
            "btn_twin",
            "btn_eval",
        ):
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, enabled=not busy)
        if dpg.does_item_exist("busy_label"):
            dpg.set_value(
                "busy_label",
                f"занято: {reason}" if busy else "свободно",
            )

    def _g1_task_value() -> str:
        label = str(dpg.get_value("g1_task") or "Стойка")
        for key, ru in _TASK_LABELS.items():
            if label == ru or label == key:
                return key if key != "none" else "stand_balance"
        return "stand_balance"

    def _demo_task_value() -> str:
        label = str(dpg.get_value("demo_task") or "Нет")
        for key, ru in _TASK_LABELS.items():
            if label == ru or label == key:
                return key
        return "none"

    def _demo_policy_value() -> str:
        label = str(dpg.get_value("demo_policy") or "Нули")
        for key, ru in _POLICY_LABELS.items():
            if label == ru or label == key:
                return key
        return "zeros"

    def _sync_robot_defaults() -> None:
        robot = _robot()
        spec = get_robot(robot)
        is_g1 = robot == "g1"
        if dpg.does_item_exist("g1_task"):
            dpg.configure_item("g1_task", show=is_g1)
        dpg.set_value("out_dir", spec.default_out_dir)
        dpg.set_value("timesteps", spec.default_timesteps)
        dpg.set_value("n_envs", spec.default_n_envs)
        dpg.set_value("n_steps", spec.default_n_steps)
        dpg.set_value("lr", spec.default_lr)
        # Не подставлять resume молча — только по кнопке «Продолжить с итерации».
        dpg.set_value("resume_ckpt", "")
        settings.last_robot = robot
        _refresh_model_combo(for_robot=robot)
        _refresh_iterations()
        _set_status(
            f"робот={spec.display()}: параметры из каталога. "
            "Стартовая политика пуста (с нуля). Подключите .pt для resume "
            "или .py/.onnx для просмотра."
        )

    def _request(*, view_live: bool) -> TrainRequest:
        robot = _robot()
        task = _g1_task_value()
        if task not in ("stand_balance", "avoid_obstacles"):
            task = "stand_balance"
        return TrainRequest(
            robot=robot,  # type: ignore[arg-type]
            timesteps=max(256, _read_int("timesteps", 50_000)),
            n_envs=max(1, _read_int("n_envs", 1)),
            n_steps=max(32, _read_int("n_steps", 256)),
            lr=max(1e-6, _read_float("lr", 3e-4)),
            seed=_read_int("seed", 0),
            out_dir=_out_dir(),
            view_every=_read_int("view_every", 0),
            view_live=view_live,
            g1_task=task,  # type: ignore[arg-type]
            resume_from=_resume_path(),
        )

    def _on_update(info: dict[str, Any]) -> None:
        total = max(1.0, float(info["total_timesteps"]))
        done = float(info["timesteps"])
        pct = 100.0 * done / total
        with lock:
            t0 = float(state.get("train_t0") or time.time())
            state["progress"] = pct
        elapsed = max(1e-3, time.time() - t0)
        rate = done / elapsed
        remain = (total - done) / rate if rate > 0 else 0.0
        eta = f"ETA ~{int(remain // 60)}м {int(remain % 60)}с" if remain > 0 else ""
        with lock:
            state["eta"] = eta
            curve = list(state.get("curve") or [])
            curve.append(float(info.get("mean_ep_return") or 0.0))
            state["curve"] = curve[-200:]
            primary = list(state.get("curve_x") or [])
            if "primary_value" in info:
                primary.append(float(info.get("primary_value") or 0.0))
                state["curve_x"] = primary[-200:]
            lengths = list(state.get("curve_len") or [])
            if "mean_ep_length" in info:
                lengths.append(float(info.get("mean_ep_length") or 0.0))
                state["curve_len"] = lengths[-200:]
        primary_txt = ""
        if "primary_value" in info:
            primary_txt = f"  {info.get('primary_metric', 'metric')}={float(info['primary_value']):.2f}"
        _set_status(
            f"обучение… update={info['update']}  "
            f"steps={info['timesteps']}/{info['total_timesteps']} ({pct:.0f}%)  "
            f"episodes={info['episodes']}  "
            f"mean_return={info['mean_ep_return']:.1f}  "
            f"best={info['best_return']:.1f}{primary_txt}  {eta}"
        )

    def _refresh_curve_plot() -> None:
        with lock:
            ys = list(state.get("curve") or [])
            y_primary = list(state.get("curve_x") or [])
            y_len = list(state.get("curve_len") or [])
        if dpg.does_item_exist("curve_series"):
            if ys:
                xs = list(range(len(ys)))
                dpg.set_value("curve_series", [xs, ys])
            else:
                dpg.set_value("curve_series", [[], []])
        if dpg.does_item_exist("curve_series_primary"):
            if y_primary:
                dpg.set_value("curve_series_primary", [list(range(len(y_primary))), y_primary])
            else:
                dpg.set_value("curve_series_primary", [[], []])
        if dpg.does_item_exist("curve_series_len"):
            if y_len:
                dpg.set_value("curve_series_len", [list(range(len(y_len))), y_len])
            else:
                dpg.set_value("curve_series_len", [[], []])
        if dpg.does_item_exist("curve_x"):
            dpg.fit_axis_data("curve_x")
        if dpg.does_item_exist("curve_y"):
            dpg.fit_axis_data("curve_y")

    def _train_worker(*, view_live: bool) -> None:
        try:
            req = _request(view_live=view_live)
            with lock:
                state["train_t0"] = time.time()
                state["curve"] = []
                state["curve_x"] = []
                state["curve_len"] = []
                state["progress"] = 0.0
            resume_note = f" resume={req.resume_from}" if req.resume_from else ""
            _set_status(
                f"старт {req.robot}: timesteps={req.timesteps} envs={req.n_envs} "
                f"lr={req.lr} out={req.out_dir}{resume_note}"
            )
            path = train_robot(
                req,
                on_update=_on_update,
                should_stop=lambda: bool(state["stop"]),
            )
            if req.robot == "g1":
                settings.last_ckpt_g1 = str(path)
                if dpg.does_item_exist("demo_ckpt"):
                    dpg.set_value("demo_ckpt", str(path))
                    settings.last_demo_ckpt = str(path)
            else:
                settings.last_ckpt_ant = str(path)
                settings.extra[f"last_ckpt_{req.robot}"] = str(path)
            save_settings(settings)
            curves = read_train_curves(req.out_dir, req.robot)  # type: ignore[arg-type]
            with lock:
                state["curve"] = curves.get("return") or state.get("curve") or []
                state["curve_x"] = curves.get("x_distance") or curves.get("survival") or []
                state["curve_len"] = curves.get("length") or []
                state["progress"] = 100.0
            write_run_summary(
                req.out_dir,
                {
                    "robot": req.robot,
                    "checkpoint": str(path),
                    "timesteps": req.timesteps,
                    "resume_from": str(req.resume_from) if req.resume_from else None,
                    "finished": datetime.now().isoformat(timespec="seconds"),
                },
            )
            _set_status(f"обучение готово: {path}. Автооценка политик…")
            try:
                metrics = compare_policies(
                    robot=req.robot,
                    checkpoint=path,
                    episodes=3,
                    seed=req.seed,
                    g1_task=req.g1_task,
                )
                write_experiment_card(
                    req.out_dir,
                    robot=req.robot,
                    checkpoint=path,
                    train_cfg={
                        "timesteps": req.timesteps,
                        "n_envs": req.n_envs,
                        "n_steps": req.n_steps,
                        "lr": req.lr,
                        "seed": req.seed,
                        "resume_from": str(req.resume_from) if req.resume_from else None,
                        "g1_task": req.g1_task,
                    },
                    metrics=metrics,
                )
                report = " | ".join(m.summary_ru() for m in metrics)
                _set("eval", report)
                _set_status(
                    f"готово: {path}\n{report}\n"
                    "«Смотреть» — viewer; вкладка «Оценка» — подробности"
                )
            except Exception as eval_exc:  # noqa: BLE001
                _set_status(
                    f"готово: {path}  логи в {req.out_dir}  "
                    f"(автооценка не удалась: {eval_exc})"
                )
            _refresh_models()
            _refresh_runs()
            _refresh_iterations()
        except Exception as exc:  # noqa: BLE001
            _set_status(f"ошибка: {exc}\n{traceback.format_exc()[-400:]}")
        finally:
            with lock:
                state["stop"] = False
            _set_busy(False)

    def make_new_run_folder() -> None:
        robot = _robot()
        path = new_run_dir(robot)
        dpg.set_value("out_dir", str(path))
        dpg.set_value("resume_ckpt", "")
        _refresh_iterations()
        _set_status(f"новый прогон: {path} (resume очищен)")

    def start_train(view_live: bool = False) -> None:
        with lock:
            if state["busy"]:
                _set_status(f"уже идёт работа ({state['busy_reason']}) — «Стоп»")
                return
        if g1.alive:
            _set_status("сначала закройте G1 viewer (занят отдельный процесс)")
            return
        try:
            _resume_path(check=True)
        except ValueError as exc:
            _set_status(f"стартовая модель не подходит: {exc}")
            return
        if view_live:
            ve = _read_int("view_every", 0)
            if ve <= 0:
                dpg.set_value("view_every", 1)
            _set_status(
                "live viewer: после каждого PPO update откроется MuJoCo — "
                "закройте окно viewer, чтобы обучение продолжилось"
            )
        _set_busy(True, "обучение" + ("+viewer" if view_live else ""))
        with lock:
            state["stop"] = False
        threading.Thread(
            target=_train_worker,
            kwargs={"view_live": view_live},
            daemon=True,
            name="sim-lab-train",
        ).start()

    def stop_train() -> None:
        with lock:
            state["stop"] = True
        _set_status("остановка после текущего PPO update…")

    def watch_ckpt() -> None:
        with lock:
            if state["busy"]:
                _set_status("дождитесь конца работы или «Стоп»")
                return
        if g1.alive:
            _set_status("закройте G1 viewer перед просмотром")
            return
        robot = _robot()
        policy = _policy_path(check_resume=False)
        ckpt: Path | None
        if policy is not None and policy.is_file():
            ckpt = policy
        else:
            ckpt = resolve_watch_checkpoint(robot, _out_dir())  # type: ignore[arg-type]
        if ckpt is None or not Path(ckpt).is_file():
            if robot == "g1":
                _set_status(
                    "нет G1 .pt для просмотра. Откройте вкладку «G1 демо» (stand/ONNX) "
                    "или выберите обученный чекпоинт."
                )
            else:
                _set_status("нет политики: обучите, выберите .pt/.py или итерацию")
            return
        if robot == "g1" and Path(ckpt).suffix.lower() != ".pt":
            _set_status(
                f"G1 формат {Path(ckpt).suffix}: смотрите во вкладке «G1 демо». "
                "Кнопка «Смотреть» — для PPO .pt."
            )
            return
        task = _g1_task_value()

        def _run() -> None:
            _set_busy(True, "viewer")
            try:
                _set_status(f"viewer {robot}: {ckpt} (закройте окно MuJoCo)")
                speed = _read_float("sim_speed", settings.sim_speed or 1.0)
                watch_robot(robot, ckpt, g1_task=task, sim_speed=speed)  # type: ignore[arg-type]
                _set_status("viewer закрыт")
            except Exception as exc:  # noqa: BLE001
                _set_status(f"ошибка viewer: {exc}")
            finally:
                _set_busy(False)

        threading.Thread(target=_run, daemon=True, name="sim-lab-watch").start()

    def validate_start_policy() -> None:
        p = _policy_path(check_resume=False)
        if p is None:
            _set_status("стартовая политика пуста — обучение будет с нуля")
            return
        robot = _robot()
        result = validate_model(p, robot=robot, for_resume=False)
        note = explain_policy_role(p, robot=robot)
        if result.get("ok"):
            warn = result.get("warning") or ""
            _set_status(f"OK политика: {p.name}  {note}  {warn}".strip())
        else:
            _set_status(f"политика не загрузилась: {result.get('error')}  |  {note}")

    def _safe_open(path: Path) -> None:
        try:
            open_path_os(path)
            _set_status(f"открыт {path.resolve()}")
        except Exception as exc:  # noqa: BLE001
            _set_status(f"не удалось открыть: {exc}")

    def open_curve() -> None:
        _safe_open(_out_dir() / "learning_curve.svg")

    def open_log_txt() -> None:
        out = _out_dir()
        for name in ("train_log.txt", "train_report.txt"):
            p = out / name
            if p.is_file():
                _safe_open(p)
                return
        _set_status(f"нет TXT-лога в {out} — сначала обучите")

    def open_out_folder() -> None:
        out = _out_dir()
        try:
            open_folder_os(out)
            _set_status(f"папка: {out.resolve()}")
        except OSError as exc:
            _set_status(f"не удалось открыть папку: {exc}")

    def copy_logs_to_downloads() -> None:
        out = _out_dir()
        downloads = Path.home() / "Downloads"
        if not downloads.is_dir():
            downloads = Path.home() / "Загрузки"
        if not downloads.is_dir():
            _set_status("папка Downloads/Загрузки не найдена")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = downloads / f"sim_lab_logs_{stamp}"
        dest.mkdir(parents=True, exist_ok=True)
        copied = 0
        for name in (
            "train_log.txt",
            "train_report.txt",
            "train_log.csv",
            "learning_curve.svg",
            "summary.json",
            "sim_lab_summary.json",
            "ant_ppo.pt",
            "g1_ppo.pt",
            "best.pt",
            "last.pt",
            "experiment.json",
            "experiment_report.txt",
        ):
            src = out / name
            if src.is_file():
                shutil.copy2(src, dest / name)
                copied += 1
        it_dir = out / "iterations"
        if it_dir.is_dir():
            dest_it = dest / "iterations"
            dest_it.mkdir(exist_ok=True)
            for src in it_dir.glob("*.pt"):
                shutil.copy2(src, dest_it / src.name)
                copied += 1
        if copied == 0:
            _set_status(f"нечего копировать из {out}")
            return
        try:
            open_folder_os(dest)
        except OSError:
            pass
        _set_status(f"скопировано {copied} файл(ов) → {dest}")

    def _apply_train_request(req: TrainRequest, note: str) -> None:
        dpg.set_value("n_envs", req.n_envs)
        dpg.set_value("lr", req.lr)
        dpg.set_value("seed", req.seed)
        dpg.set_value("view_every", 0)
        dpg.set_value("timesteps", req.timesteps)
        dpg.set_value("n_steps", req.n_steps)
        dpg.set_value("out_dir", str(req.out_dir))
        _set_status(note)

    def apply_preset_quick() -> None:
        req = quick_train_request(_robot())  # type: ignore[arg-type]
        _apply_train_request(req, "пресет «быстрый тест» — короткое обучение для проверки")

    def apply_preset_defense() -> None:
        req = defense_train_request(_robot())  # type: ignore[arg-type]
        _apply_train_request(req, "пресет «для защиты» — нажмите «Обучить» или «Сценарий защиты»")

    def apply_preset_full() -> None:
        req = full_train_request(_robot())  # type: ignore[arg-type]
        _apply_train_request(req, "пресет «полное обучение» — дольше, лучше качество походки")

    def run_defense_scenario() -> None:
        """Короткий сценарий: пресет → обучение → подсказка демо/артефакты."""
        with lock:
            if state["busy"]:
                _set_status("дождитесь конца текущей работы")
                return
        apply_preset_defense()
        # Для живой защиты — укороченный прогон, если пользователь не менял.
        robot = _robot()
        if robot == "g1" and _read_int("timesteps", 0) > 20_000:
            dpg.set_value("timesteps", 8_000)
        elif robot != "g1" and _read_int("timesteps", 0) > 40_000:
            dpg.set_value("timesteps", 30_000)
        _set("defense_step", "train")
        _set_status("сценарий защиты: обучение… затем автооценка, «Смотреть» и G1 демо")
        start_train(False)

    def pick_file(tag: str, extensions: list[str]) -> None:
        def _cb(sender: Any, app_data: dict[str, Any]) -> None:  # noqa: ARG001
            selections = app_data.get("selections") or {}
            if selections:
                path = next(iter(selections.values()))
                dpg.set_value(tag, path)
                _set_status(f"выбран файл → {path}")

        with dpg.file_dialog(
            directory_selector=False,
            show=True,
            callback=_cb,
            width=700,
            height=400,
            default_path=str(Path.cwd()),
        ):
            for ext in extensions:
                dpg.add_file_extension(ext, color=(150, 255, 150, 255))
            dpg.add_file_extension(".*")

    def pick_folder(tag: str) -> None:
        def _cb(sender: Any, app_data: dict[str, Any]) -> None:  # noqa: ARG001
            path = app_data.get("file_path_name") or app_data.get("current_path")
            if path:
                dpg.set_value(tag, path)
                _set_status(f"папка → {path}")

        with dpg.file_dialog(
            directory_selector=True,
            show=True,
            callback=_cb,
            width=700,
            height=400,
            default_path=str(Path.cwd()),
        ):
            pass

    # --- G1 ---
    def _g1_send(msg: dict[str, Any]) -> None:
        try:
            g1.send(msg)
            _set("g1", f"команда {msg.get('cmd')} отправлена")
        except Exception as exc:  # noqa: BLE001
            _set("g1", str(exc))

    def _sim_speed_value() -> float:
        if dpg.does_item_exist("sim_speed"):
            return max(0.1, _read_float("sim_speed", settings.sim_speed or 1.0))
        return max(0.1, float(settings.sim_speed or 1.0))

    def apply_sim_speed() -> None:
        speed = _sim_speed_value()
        settings.sim_speed = speed
        save_settings(settings)
        if g1.alive:
            _g1_send({"cmd": "set_speed", "speed": speed})
        _set_status(f"скорость симуляции {speed}× (G1 сразу; Ant — при следующем «Смотреть»)")

    def g1_open() -> None:
        with lock:
            if state["busy"]:
                _set("g1", f"занято ({state['busy_reason']}) — дождитесь")
                return
        try:
            Path("sim_lab_g1_demo").mkdir(parents=True, exist_ok=True)
            speed = _sim_speed_value()
            # Не zeros: иначе робот падает на первом «Старт».
            g1.start(
                log_path="sim_lab_g1_demo/run.npz",
                policy=settings.g1_default_policy or "stand",
                task=settings.g1_default_task or "stand_balance",
                sim_speed=speed,
            )
            if dpg.does_item_exist("demo_task"):
                dpg.set_value("demo_task", _TASK_LABELS.get("stand_balance", "Стойка"))
            if dpg.does_item_exist("demo_policy"):
                dpg.set_value("demo_policy", _POLICY_LABELS.get("stand", "Стойка (assist)"))
            _set(
                "g1",
                f"G1 viewer: стойка (stand), скорость {speed}×. "
                "Нажмите «Старт» — должен держаться, не падать.",
            )
        except Exception as exc:  # noqa: BLE001
            _set("g1", f"не удалось открыть viewer: {exc}")

    def g1_safe_stand() -> None:
        """Один клик: стойка + stand-политика (не падает)."""
        if not g1.alive:
            g1_open()
        _g1_send({"cmd": "set_task", "task": "stand_balance"})
        _g1_send({"cmd": "set_policy", "policy": "stand"})
        if dpg.does_item_exist("demo_task"):
            dpg.set_value("demo_task", _TASK_LABELS["stand_balance"])
        if dpg.does_item_exist("demo_policy"):
            dpg.set_value("demo_policy", _POLICY_LABELS["stand"])
        _g1_send({"cmd": "restart"})
        _set("g1", "безопасная стойка: задача=стойка, политика=stand — «Старт»")

    def g1_close() -> None:
        g1.stop()
        _set("g1", "G1 viewer закрыт")

    def g1_apply_task_policy() -> None:
        task = _demo_task_value()
        policy = _demo_policy_value()
        if policy == "zeros":
            _set(
                "g1",
                "политика «Нули» роняет G1. Выберите «Стойка (assist)» или нажмите "
                "«Безопасная стойка».",
            )
            return
        if policy in ("walk", "goto") and not ort_ok:
            _set(
                "g1",
                f"политика {policy} требует ONNX: {ort_msg}. "
                "Установите: pip install onnxruntime",
            )
            return
        _g1_send({"cmd": "set_task", "task": task})
        _g1_send({"cmd": "set_policy", "policy": policy})

    def g1_set_goal() -> None:
        _g1_send(
            {
                "cmd": "set_goal",
                "x": _read_float("demo_goal_x", 2.0),
                "y": _read_float("demo_goal_y", 0.0),
            }
        )

    def g1_load_ckpt() -> None:
        path = str(dpg.get_value("demo_ckpt") or "").strip()
        if not path:
            path = str(checkpoint_path("g1", Path(settings.default_out_g1)))
        _g1_send({"cmd": "load_checkpoint", "path": path})
        settings.last_demo_ckpt = path
        save_settings(settings)

    def load_train_ckpt_to_demo() -> None:
        ckpt = checkpoint_path("g1", _out_dir())
        if not ckpt.is_file():
            alt = Path(settings.last_ckpt_g1) if settings.last_ckpt_g1 else None
            if alt and alt.is_file():
                ckpt = alt
            else:
                _set_status(f"нет G1 чекпоинта: {ckpt}")
                return
        if dpg.does_item_exist("demo_ckpt"):
            dpg.set_value("demo_ckpt", str(ckpt))
        settings.last_demo_ckpt = str(ckpt)
        save_settings(settings)
        if g1.alive:
            _g1_send({"cmd": "load_checkpoint", "path": str(ckpt)})
            _g1_send({"cmd": "set_policy", "policy": "mlp"})
            _set_status(f"чекпоинт в демо: {ckpt}")
        else:
            _set_status(f"путь демо обновлён: {ckpt} — откройте G1 viewer и «Загрузить»")

    # --- Models ---
    def _refresh_model_combo(*, for_robot: str | None = None) -> None:
        robot = for_robot or _robot()
        entries = filter_models(
            list(state.get("model_entries") or []),
            robot=robot,  # type: ignore[arg-type]
            for_train_resume=True,
        )
        labels = [e.display() for e in entries] or ["(нет PPO .pt для этого робота)"]
        mapping = {e.display(): e for e in entries}
        with lock:
            state["model_labels"] = labels
            state["model_by_label"] = mapping
        if dpg.does_item_exist("model_combo"):
            dpg.configure_item("model_combo", items=labels)
            dpg.set_value("model_combo", labels[0])

    def _refresh_models() -> None:
        entries = scan_models()
        with lock:
            state["model_entries"] = entries
        all_labels = [e.display() for e in entries] or ["(пусто)"]
        if dpg.does_item_exist("models_list"):
            dpg.configure_item("models_list", items=all_labels)
            dpg.set_value("models_list", all_labels[0])
        _refresh_model_combo()
        _set("models_msg", f"найдено моделей: {len(entries)} ({ort_msg})")

    def _refresh_runs() -> None:
        runs = find_recent_runs()
        labels = [f"{p.name}  ({p})" for p in runs] or ["(нет прогонов)"]
        mapping = {lab: p for lab, p in zip(labels, runs)}
        with lock:
            state["run_labels"] = labels
            state["run_by_label"] = mapping
        if dpg.does_item_exist("runs_combo"):
            dpg.configure_item("runs_combo", items=labels)
            dpg.set_value("runs_combo", labels[0])
        _refresh_iterations()

    def _resolve_model_entry(prefer_list: bool = False) -> Any:
        entries = list(state.get("model_entries") or [])
        labels_to_try: list[str] = []
        if prefer_list and dpg.does_item_exist("models_list"):
            labels_to_try.append(str(dpg.get_value("models_list") or ""))
        if dpg.does_item_exist("model_combo"):
            labels_to_try.append(str(dpg.get_value("model_combo") or ""))
        if dpg.does_item_exist("models_list"):
            labels_to_try.append(str(dpg.get_value("models_list") or ""))
        by_label = dict(state.get("model_by_label") or {})
        for lab in labels_to_try:
            if not lab:
                continue
            if lab in by_label:
                return by_label[lab]
            for e in entries:
                if e.display() == lab:
                    return e
        return None

    def apply_selected_model_to_resume(*, from_models_tab: bool = False) -> None:
        entry = _resolve_model_entry(prefer_list=from_models_tab)
        if entry is None:
            _set_status("модель не выбрана")
            return
        dpg.set_value("resume_ckpt", str(entry.path))
        if entry.robot in ("ant", "g1") and dpg.does_item_exist("robot"):
            # Не вызывать полный _sync_robot_defaults — он очищает resume.
            dpg.set_value("robot", _robot_display(entry.robot))
            is_g1 = entry.robot == "g1"
            if dpg.does_item_exist("g1_task"):
                dpg.configure_item("g1_task", show=is_g1)
            settings.last_robot = entry.robot
            _refresh_model_combo(for_robot=entry.robot)
        if entry.kind != "ppo_pt":
            _set_status(
                f"подключена политика для просмотра/оценки: {entry.path.name} "
                f"({entry.kind}). PPO-resume только из .pt."
            )
            return
        try:
            from sim_runtime.models import assert_resume_compatible

            assert_resume_compatible(entry.path, entry.robot if entry.robot != "any" else _robot())
        except ValueError as exc:
            _set_status(f"файл выбран, но resume недоступен: {exc}")
            return
        _set_status(f"подключена модель к дообучению: {entry.path}")

    def apply_model_to_demo() -> None:
        label = str(dpg.get_value("models_list") or "")
        entry = None
        for e in state.get("model_entries") or []:
            if e.display() == label:
                entry = e
                break
        if entry is None:
            _set("models_msg", "выберите модель в списке")
            return
        if entry.kind not in ("ppo_pt", "onnx"):
            _set("models_msg", "в демо удобнее .pt (mlp) или ONNX walk")
        dpg.set_value("demo_ckpt", str(entry.path))
        if g1.alive and entry.kind == "ppo_pt":
            _g1_send({"cmd": "load_checkpoint", "path": str(entry.path)})
            _g1_send({"cmd": "set_policy", "policy": "mlp"})
        _set("models_msg", f"в демо: {entry.path}")

    def do_import_model() -> None:
        def _cb(sender: Any, app_data: dict[str, Any]) -> None:  # noqa: ARG001
            selections = app_data.get("selections") or {}
            if not selections:
                return
            src = Path(next(iter(selections.values())))
            try:
                entry = import_model(src, robot_hint=_robot())  # type: ignore[arg-type]
                _refresh_models()
                _set("models_msg", f"импортировано → {entry.path}")
            except Exception as exc:  # noqa: BLE001
                _set("models_msg", f"импорт ошибка: {exc}")

        with dpg.file_dialog(
            directory_selector=False,
            show=True,
            callback=_cb,
            width=700,
            height=400,
            default_path=str(Path.cwd()),
        ):
            dpg.add_file_extension(".pt", color=(150, 255, 150, 255))
            dpg.add_file_extension(".npz", color=(150, 200, 255, 255))
            dpg.add_file_extension(".onnx", color=(255, 200, 150, 255))
            dpg.add_file_extension(".py", color=(200, 255, 200, 255))
            dpg.add_file_extension(".*")

    def do_validate_model() -> None:
        label = str(dpg.get_value("models_list") or "")
        entry = None
        for e in state.get("model_entries") or []:
            if e.display() == label:
                entry = e
                break
        if entry is None:
            _set("models_msg", "выберите модель")
            return
        robot = entry.robot if entry.robot != "any" else _robot()
        result = validate_model(entry.path, robot=robot)
        if result.get("ok"):
            _set("models_msg", f"OK: {entry.path.name} action_dim={result.get('action_dim')}")
        else:
            _set("models_msg", f"ошибка: {result.get('error')}")

    def open_selected_run() -> None:
        label = str(dpg.get_value("runs_combo") or "")
        path = (state.get("run_by_label") or {}).get(label)
        if path is None:
            return
        dpg.set_value("out_dir", str(path))
        # Не подставляем resume молча — только график и список итераций.
        curves = read_train_curves(path, _robot())  # type: ignore[arg-type]
        with lock:
            state["curve"] = curves.get("return") or []
            state["curve_x"] = curves.get("x_distance") or curves.get("survival") or []
            state["curve_len"] = curves.get("length") or []
        _refresh_curve_plot()
        _refresh_iterations()
        try:
            open_folder_os(path)
        except OSError:
            pass
        _set_status(
            f"прогон: {path}. Resume не подставлен — выберите итерацию → «Продолжить»."
        )

    def _refresh_iterations() -> None:
        entries = list_iterations(_out_dir())
        labels = [e.display() for e in entries] or ["(нет итераций)"]
        mapping = {e.display(): e for e in entries}
        with lock:
            state["iter_labels"] = labels
            state["iter_by_label"] = mapping
        if dpg.does_item_exist("iter_combo"):
            dpg.configure_item("iter_combo", items=labels)
            dpg.set_value("iter_combo", labels[0])

    def _selected_iteration_path() -> Path | None:
        label = str(dpg.get_value("iter_combo") or "")
        entry = (state.get("iter_by_label") or {}).get(label)
        if entry is None:
            return None
        return Path(entry.path)

    def continue_from_iteration() -> None:
        path = _selected_iteration_path()
        if path is None or not path.is_file():
            _set_status("выберите итерацию в списке")
            return
        if path.suffix.lower() != ".pt":
            _set_status("для resume нужна итерация .pt")
            return
        try:
            from sim_runtime.models import assert_resume_compatible

            assert_resume_compatible(path, _robot())
        except ValueError as exc:
            _set_status(f"итерация не подходит для resume: {exc}")
            return
        dpg.set_value("resume_ckpt", str(path))
        _set_status(f"стартовая модель ← {path.name}. Можно «Обучить» (дообучение).")

    def watch_iteration() -> None:
        path = _selected_iteration_path()
        if path is None or not path.is_file():
            _set_status("выберите итерацию")
            return
        dpg.set_value("resume_ckpt", str(path))
        watch_ckpt()

    def save_iteration_to_library() -> None:
        path = _selected_iteration_path()
        if path is None or not path.is_file():
            # fallback: текущий best
            path = resolve_watch_checkpoint(_robot(), _out_dir())  # type: ignore[arg-type]
        if path is None or not path.is_file():
            _set_status("нет итерации для сохранения")
            return
        dest = promote_iteration_to_library(path, robot=_robot(), label=path.stem)
        _refresh_models()
        _set_status(f"сохранено в библиотеку: {dest}")

    # --- Twin / bench ---
    def do_twin() -> None:
        with lock:
            if state["busy"]:
                return
        log = Path(str(dpg.get_value("twin_log") or "").strip())
        robot = "g1" if "g1" in str(dpg.get_value("twin_robot") or "g1").lower() else "ant"

        def _run() -> None:
            _set_busy(True, "twin")
            try:
                rep = run_twin(robot, log)  # type: ignore[arg-type]
                _set("twin", f"готово: {rep}")
            except Exception as exc:  # noqa: BLE001
                _set("twin", f"ошибка twin: {exc}")
            finally:
                _set_busy(False)

        threading.Thread(target=_run, daemon=True, name="sim-lab-twin").start()

    def do_reports() -> None:
        out = Path(str(dpg.get_value("reports_dir") or "reports"))
        try:
            path = build_reports(out)
            _set("twin", f"отчёт: {path}")
            open_path_os(path)
        except Exception as exc:  # noqa: BLE001
            _set("twin", f"ошибка отчёта: {exc}")

    def do_bench() -> None:
        robot = _robot()

        def _run() -> None:
            _set_busy(True, "bench")
            try:
                msg = run_bench_quick(robot)  # type: ignore[arg-type]
                _set("bench", msg)
            except Exception as exc:  # noqa: BLE001
                _set("bench", f"ошибка: {exc}")
            finally:
                _set_busy(False)

        threading.Thread(target=_run, daemon=True, name="sim-lab-bench").start()

    def do_job() -> None:
        manifest = Path(str(dpg.get_value("job_manifest") or "docs/jobs/roadmap_smoke.json"))

        def _run() -> None:
            _set_busy(True, "job")
            try:
                msg = run_job_manifest(manifest)
                _set("bench", msg)
            except Exception as exc:  # noqa: BLE001
                _set("bench", f"ошибка job: {exc}")
            finally:
                _set_busy(False)

        threading.Thread(target=_run, daemon=True, name="sim-lab-job").start()

    def run_eval_compare() -> None:
        with lock:
            if state["busy"]:
                _set("eval", "дождитесь конца текущей работы")
                return
        robot = _robot()
        ckpt = _resume_path(check=False) or checkpoint_path(robot, _out_dir())  # type: ignore[arg-type]

        def _run() -> None:
            _set_busy(True, "оценка")
            try:
                metrics = compare_policies(
                    robot=robot,  # type: ignore[arg-type]
                    checkpoint=ckpt if Path(ckpt).is_file() else None,
                    episodes=5,
                    seed=_read_int("seed", 0),
                    g1_task=_g1_task_value(),
                )
                report = "\n".join(m.summary_ru() for m in metrics)
                _set("eval", report)
                if Path(ckpt).is_file():
                    write_experiment_card(
                        _out_dir(),
                        robot=robot,
                        checkpoint=ckpt,
                        train_cfg={"source": "manual_eval", "out_dir": str(_out_dir())},
                        metrics=metrics,
                    )
            except Exception as exc:  # noqa: BLE001
                _set("eval", f"ошибка оценки: {exc}")
            finally:
                _set_busy(False)

        threading.Thread(target=_run, daemon=True, name="sim-lab-eval").start()

    def save_ui_settings() -> None:
        settings.default_out_ant = str(dpg.get_value("set_out_ant") or "sim_lab_ant")
        settings.default_out_g1 = str(dpg.get_value("set_out_g1") or "sim_lab_g1")
        settings.reports_dir = str(dpg.get_value("reports_dir") or "reports")
        settings.twin_log = str(dpg.get_value("twin_log") or settings.twin_log)
        settings.sim_speed = _sim_speed_value()
        save_settings(settings)
        _set_status(f"настройки сохранены → {Path.cwd() / 'sim_lab_settings.json'}")

    def _tick() -> None:
        with lock:
            text = state["status"]
            g1_text = state["g1"]
            twin_text = state["twin"]
            bench_text = state["bench"]
            models_text = state["models_msg"]
            eval_text = state["eval"]
            progress = float(state.get("progress") or 0.0)
            eta = str(state.get("eta") or "")
        if dpg.does_item_exist("status_label"):
            dpg.set_value("status_label", text)
        if dpg.does_item_exist("progress_bar"):
            dpg.set_value("progress_bar", progress / 100.0)
        if dpg.does_item_exist("progress_text"):
            dpg.set_value("progress_text", f"{progress:.0f}%  {eta}")
        if dpg.does_item_exist("twin_status"):
            dpg.set_value("twin_status", twin_text)
        if dpg.does_item_exist("bench_status"):
            dpg.set_value("bench_status", bench_text)
        if dpg.does_item_exist("models_status"):
            dpg.set_value("models_status", models_text)
        if dpg.does_item_exist("eval_status"):
            dpg.set_value("eval_status", eval_text)
        _refresh_curve_plot()

        latest = g1.poll_status()
        if latest:
            if latest.get("closed"):
                g1_text = str(latest.get("message") or "G1 viewer закрыт")
                _set("g1", g1_text)
            else:
                g1_text = (
                    f"задача={latest.get('task')} политика={latest.get('policy')} "
                    f"статус={latest.get('episode_status')} "
                    f"шаги={latest.get('steps_done')} "
                    f"return={float(latest.get('episode_return') or 0):.3f} "
                    f"upright={float(latest.get('upright') or 0):.2f} "
                    f"props={latest.get('props_count')} "
                    f"| {latest.get('message') or ''}"
                )
                _set("g1", g1_text)
        if dpg.does_item_exist("g1_status_label"):
            dpg.set_value("g1_status_label", g1_text)

        # После сценария защиты — подсказка
        with lock:
            step = state.get("defense_step")
            busy = state["busy"]
        if step == "train" and not busy:
            _set("defense_step", "")
            _set_status(
                "сценарий защиты: обучение завершено → «Смотреть чекпоинт» "
                "или «В демо» + вкладка G1 + «Сохранить NPZ»"
            )

    # --- UI layout ---
    dpg.create_context()
    _bind_cyrillic_font(dpg)
    with dpg.theme() as global_theme:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (22, 26, 32), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (28, 33, 41), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Button, (46, 110, 168), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (62, 132, 196), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (36, 90, 140), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (34, 40, 50), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Header, (46, 110, 168), category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 4, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 12, 10, category=dpg.mvThemeCat_Core)
    dpg.bind_theme(global_theme)
    dpg.create_viewport(
        title=f"{APP_NAME} — Ant / Hopper / Walker / Cheetah / G1  v{APP_VERSION}",
        width=980,
        height=900,
    )
    with dpg.window(label=APP_NAME, tag="main", width=960, height=880):
        dpg.add_text(f"{APP_NAME} v{APP_VERSION}  ·  обучение  ·  демо  ·  оценка  ·  twin  ·  модели")
        dpg.add_text("свободно", tag="busy_label")
        with dpg.group(horizontal=True):
            dpg.add_text("Скорость симуляции")
            dpg.add_input_float(
                label="×",
                default_value=float(settings.sim_speed or 1.0),
                tag="sim_speed",
                width=80,
                format="%.2f",
                min_value=0.25,
                max_value=4.0,
            )
            dpg.add_button(label="0.25×", width=55, callback=lambda: (dpg.set_value("sim_speed", 0.25), apply_sim_speed()))
            dpg.add_button(label="1×", width=40, callback=lambda: (dpg.set_value("sim_speed", 1.0), apply_sim_speed()))
            dpg.add_button(label="2×", width=40, callback=lambda: (dpg.set_value("sim_speed", 2.0), apply_sim_speed()))
            dpg.add_button(label="4×", width=40, callback=lambda: (dpg.set_value("sim_speed", 4.0), apply_sim_speed()))
            dpg.add_button(label="Применить", width=100, callback=lambda: apply_sim_speed())
        if not ort_ok:
            dpg.add_text(
                f"ONNX: {ort_msg} — ходьба Unitree в демо недоступна",
                wrap=720,
            )
        with dpg.tab_bar(tag="tabs"):
            # ===== Обучение =====
            with dpg.tab(label="Обучение"):
                dpg.add_text(
                    "Цикл: робот (Ant/Hopper/Walker/Cheetah/G1) → настройки → политика "
                    "(.pt / .py) → обучить / смотреть → сохранить итерацию → продолжить",
                    wrap=900,
                )
                dpg.add_text("1. Робот и задача")
                _robot_items = robot_combo_items()
                _default_robot = settings.last_robot if settings.last_robot in list_robot_ids() else "ant"
                dpg.add_combo(
                    items=_robot_items,
                    default_value=_robot_display(_default_robot),
                    tag="robot",
                    width=420,
                    callback=lambda: _sync_robot_defaults(),
                )
                dpg.add_text("ant = муравей (ходьба вперёд)   ·   g1 = гуманоид Unitree")
                dpg.add_combo(
                    items=[_TASK_LABELS["stand_balance"], _TASK_LABELS["avoid_obstacles"]],
                    default_value=_TASK_LABELS["stand_balance"],
                    label="задача G1",
                    tag="g1_task",
                    width=240,
                    show=settings.last_robot == "g1",
                )
                dpg.add_separator()
                dpg.add_text("2. Пресет")
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Быстрый тест",
                        callback=lambda: apply_preset_quick(),
                        width=130,
                    )
                    dpg.add_button(
                        label="Для защиты",
                        callback=lambda: apply_preset_defense(),
                        width=120,
                    )
                    dpg.add_button(
                        label="Полное обучение",
                        callback=lambda: apply_preset_full(),
                        width=150,
                    )
                    dpg.add_button(
                        label="Сценарий защиты",
                        tag="btn_defense",
                        callback=lambda: run_defense_scenario(),
                        width=150,
                    )
                dpg.add_text("3. Параметры")
                dpg.add_input_int(label="timesteps", default_value=200_000, tag="timesteps", width=220)
                dpg.add_input_int(label="среды (envs)", default_value=1, tag="n_envs", width=220)
                dpg.add_input_int(label="шаги / rollout", default_value=256, tag="n_steps", width=220)
                dpg.add_input_float(
                    label="learning rate",
                    default_value=3e-4,
                    tag="lr",
                    width=220,
                    format="%.6f",
                )
                dpg.add_input_int(label="seed", default_value=0, tag="seed", width=220)
                dpg.add_input_int(
                    label="viewer каждые N updates (0=выкл; «+ live» сам ставит 1)",
                    default_value=0,
                    tag="view_every",
                    width=220,
                )
                with dpg.group(horizontal=True):
                    dpg.add_input_text(
                        label="папка out",
                        default_value=settings.default_out_ant,
                        tag="out_dir",
                        width=280,
                    )
                    dpg.add_button(
                        label="…",
                        width=40,
                        callback=lambda: pick_folder("out_dir"),
                    )
                    dpg.add_button(
                        label="Новый прогон runs/",
                        width=150,
                        callback=lambda: make_new_run_folder(),
                    )
                with dpg.group(horizontal=True):
                    dpg.add_input_text(
                        label="политика (.pt resume / .py смотреть)",
                        default_value="",
                        tag="resume_ckpt",
                        width=320,
                        hint="пусто = с нуля; .pt = resume; .py/.onnx = смотреть",
                    )
                    dpg.add_button(
                        label="…",
                        width=40,
                        callback=lambda: pick_file(
                            "resume_ckpt", [".pt", ".PT", ".py", ".PY", ".npz", ".onnx"]
                        ),
                    )
                    dpg.add_button(
                        label="Очистить",
                        width=90,
                        callback=lambda: dpg.set_value("resume_ckpt", ""),
                    )
                    dpg.add_button(
                        label="Проверить",
                        width=100,
                        callback=lambda: validate_start_policy(),
                    )
                dpg.add_combo(
                    items=["(обновите модели)"],
                    default_value="(обновите модели)",
                    label="готовая модель → дообучение (.pt)",
                    tag="model_combo",
                    width=420,
                )
                dpg.add_button(
                    label="Подключить выбранную модель",
                    callback=lambda: apply_selected_model_to_resume(),
                    width=240,
                )
                dpg.add_spacer(height=6)
                dpg.add_text("4. Запуск")
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Обучить",
                        tag="btn_train",
                        callback=lambda: start_train(False),
                        width=120,
                    )
                    dpg.add_button(
                        label="Обучить + live viewer",
                        tag="btn_train_live",
                        callback=lambda: start_train(True),
                        width=180,
                    )
                    dpg.add_button(label="Стоп", callback=lambda: stop_train(), width=80)
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Смотреть политику",
                        tag="btn_watch",
                        callback=lambda: watch_ckpt(),
                        width=160,
                    )
                    dpg.add_button(
                        label="В демо (G1)",
                        callback=lambda: load_train_ckpt_to_demo(),
                        width=120,
                    )
                    dpg.add_button(label="График SVG", callback=lambda: open_curve(), width=110)
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Лог TXT", callback=lambda: open_log_txt(), width=100)
                    dpg.add_button(label="Папка логов", callback=lambda: open_out_folder(), width=120)
                    dpg.add_button(
                        label="Скачать в Загрузки",
                        callback=lambda: copy_logs_to_downloads(),
                        width=160,
                    )
                dpg.add_spacer(height=4)
                dpg.add_text("5. Прогресс")
                dpg.add_progress_bar(tag="progress_bar", default_value=0.0, width=900)
                dpg.add_text("0%", tag="progress_text")
                dpg.add_text(
                    "Кривые: return (серый), главная метрика X/survival (синий), длина эпизода (зелёный)"
                )
                with dpg.plot(label="metrics", height=200, width=900, tag="curve_plot"):
                    dpg.add_plot_legend()
                    dpg.add_plot_axis(dpg.mvXAxis, label="update", tag="curve_x")
                    with dpg.plot_axis(dpg.mvYAxis, label="value", tag="curve_y"):
                        dpg.add_line_series([], [], label="return", tag="curve_series")
                        dpg.add_line_series([], [], label="X / survival", tag="curve_series_primary")
                        dpg.add_line_series([], [], label="length", tag="curve_series_len")
                dpg.add_text("История прогонов")
                with dpg.group(horizontal=True):
                    dpg.add_combo(
                        items=["(нет прогонов)"],
                        tag="runs_combo",
                        width=420,
                    )
                    dpg.add_button(label="Открыть", callback=lambda: open_selected_run(), width=90)
                    dpg.add_button(label="Обновить", callback=lambda: _refresh_runs(), width=90)
                dpg.add_text("Итерации текущего прогона")
                with dpg.group(horizontal=True):
                    dpg.add_combo(
                        items=["(нет итераций)"],
                        tag="iter_combo",
                        width=420,
                    )
                    dpg.add_button(label="Обновить", callback=lambda: _refresh_iterations(), width=90)
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Продолжить с итерации",
                        callback=lambda: continue_from_iteration(),
                        width=180,
                    )
                    dpg.add_button(
                        label="Смотреть итерацию",
                        callback=lambda: watch_iteration(),
                        width=150,
                    )
                    dpg.add_button(
                        label="Сохранить в models/",
                        callback=lambda: save_iteration_to_library(),
                        width=160,
                    )
                dpg.add_spacer(height=4)
                dpg.add_text("Статус:")
                dpg.add_text(state["status"], tag="status_label", wrap=900)

            # ===== Оценка =====
            with dpg.tab(label="Оценка"):
                dpg.add_text(
                    "Сравнение политик на одинаковых seed: нули / случайная / обученная. "
                    "Цифры пишутся в experiment.json и experiment_report.txt — для главы экспериментов.",
                    wrap=900,
                )
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Сравнить политики",
                        tag="btn_eval",
                        callback=lambda: run_eval_compare(),
                        width=180,
                    )
                    dpg.add_button(
                        label="Открыть experiment_report.txt",
                        callback=lambda: _safe_open(_out_dir() / "experiment_report.txt"),
                        width=240,
                    )
                dpg.add_spacer(height=6)
                dpg.add_text(state["eval"], tag="eval_status", wrap=900)
                dpg.add_text(
                    "Ant: return, длина эпизода, survival %, дистанция по X, скорость.\n"
                    "G1: return, длина, survival % для выбранной задачи.",
                    wrap=900,
                )

            # ===== G1 демо =====
            with dpg.tab(label="G1 демо"):
                dpg.add_text(
                    "По умолчанию открывается в стойке (stand). "
                    "Политика «Нули» роняет робота — не используйте её для демо.",
                    wrap=900,
                )
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Открыть G1 viewer", callback=lambda: g1_open(), width=160)
                    dpg.add_button(label="Закрыть viewer", callback=lambda: g1_close(), width=140)
                    dpg.add_button(
                        label="Безопасная стойка",
                        callback=lambda: g1_safe_stand(),
                        width=160,
                    )
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Старт", callback=lambda: _g1_send({"cmd": "start"}), width=80)
                    dpg.add_button(label="Пауза", callback=lambda: _g1_send({"cmd": "pause"}), width=80)
                    dpg.add_button(label="Шаг", callback=lambda: _g1_send({"cmd": "step"}), width=70)
                    dpg.add_button(
                        label="Перезапуск",
                        callback=lambda: _g1_send({"cmd": "restart"}),
                        width=110,
                    )
                dpg.add_combo(
                    items=[
                        _TASK_LABELS["none"],
                        _TASK_LABELS["stand_balance"],
                        _TASK_LABELS["avoid_obstacles"],
                    ],
                    default_value=_TASK_LABELS["stand_balance"],
                    label="задача",
                    tag="demo_task",
                    width=240,
                )
                dpg.add_combo(
                    items=[_POLICY_LABELS[k] for k in ("stand", "walk", "goto", "mlp", "hold", "zeros")],
                    default_value=_POLICY_LABELS["stand"],
                    label="политика",
                    tag="demo_policy",
                    width=240,
                )
                dpg.add_button(
                    label="Применить задачу/политику",
                    callback=lambda: g1_apply_task_policy(),
                    width=240,
                )
                with dpg.group(horizontal=True):
                    dpg.add_input_float(label="цель X", default_value=2.0, tag="demo_goal_x", width=100)
                    dpg.add_input_float(label="цель Y", default_value=0.0, tag="demo_goal_y", width=100)
                    dpg.add_button(label="Задать цель", callback=lambda: g1_set_goal(), width=120)
                dpg.add_separator()
                dpg.add_text("Объекты (props)")
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Добавить box",
                        callback=lambda: _g1_send({"cmd": "add_prop", "prop_type": "box"}),
                        width=120,
                    )
                    dpg.add_button(
                        label="Добавить cylinder",
                        callback=lambda: _g1_send({"cmd": "add_prop", "prop_type": "cylinder"}),
                        width=150,
                    )
                    dpg.add_button(
                        label="Удалить выбранный",
                        callback=lambda: _g1_send({"cmd": "remove_prop"}),
                        width=150,
                    )
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Применить props",
                        callback=lambda: _g1_send({"cmd": "apply_props"}),
                        width=140,
                    )
                    dpg.add_button(
                        label="Сохранить layout",
                        callback=lambda: _g1_send(
                            {"cmd": "save_props", "path": "sim_lab_g1_demo/props.json"}
                        ),
                        width=150,
                    )
                    dpg.add_button(
                        label="Загрузить layout",
                        callback=lambda: _g1_send(
                            {"cmd": "load_props", "path": "sim_lab_g1_demo/props.json"}
                        ),
                        width=150,
                    )
                dpg.add_separator()
                dpg.add_text("RunLog")
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Сохранить NPZ",
                        callback=lambda: _g1_send(
                            {"cmd": "save_runlog", "path": "sim_lab_g1_demo/run.npz"}
                        ),
                        width=130,
                    )
                    dpg.add_button(
                        label="Replay",
                        callback=lambda: _g1_send(
                            {"cmd": "replay", "path": "sim_lab_g1_demo/run.npz"}
                        ),
                        width=90,
                    )
                    dpg.add_button(
                        label="Compare",
                        callback=lambda: _g1_send({"cmd": "compare"}),
                        width=90,
                    )
                with dpg.group(horizontal=True):
                    dpg.add_input_text(
                        label="чекпоинт .pt",
                        default_value=settings.last_demo_ckpt,
                        tag="demo_ckpt",
                        width=320,
                    )
                    dpg.add_button(
                        label="…",
                        width=40,
                        callback=lambda: pick_file("demo_ckpt", [".pt", ".PT", ".onnx"]),
                    )
                dpg.add_button(label="Загрузить чекпоинт", callback=lambda: g1_load_ckpt(), width=180)
                dpg.add_spacer(height=8)
                dpg.add_text("Статус G1:")
                dpg.add_text(state["g1"], tag="g1_status_label", wrap=720)
                dpg.add_text(
                    "Клавиши viewer: пробел старт/пауза, R перезапуск, S сохранить, B стойка, V обход.",
                    wrap=720,
                )

            # ===== Twin / Отчёты =====
            with dpg.tab(label="Twin / Отчёты"):
                dpg.add_text("Сравнение RunLog с моделью и HTML-отчёт артефактов")
                dpg.add_combo(
                    items=["g1", "ant"],
                    default_value="g1",
                    label="робот",
                    tag="twin_robot",
                    width=120,
                )
                with dpg.group(horizontal=True):
                    dpg.add_input_text(
                        label="RunLog NPZ",
                        default_value=settings.twin_log,
                        tag="twin_log",
                        width=360,
                    )
                    dpg.add_button(
                        label="…",
                        width=40,
                        callback=lambda: pick_file("twin_log", [".npz", ".NPZ"]),
                    )
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Сравнить (twin)",
                        tag="btn_twin",
                        callback=lambda: do_twin(),
                        width=160,
                    )
                    dpg.add_button(
                        label="Собрать HTML отчёт",
                        callback=lambda: do_reports(),
                        width=180,
                    )
                dpg.add_input_text(
                    label="папка reports",
                    default_value=settings.reports_dir,
                    tag="reports_dir",
                    width=280,
                )
                dpg.add_text(state["twin"], tag="twin_status", wrap=720)

            # ===== Модели =====
            with dpg.tab(label="Модели"):
                dpg.add_text(
                    "Библиотека политик:\n"
                    "• .pt PPO — дообучение / «Смотреть» / G1 демо (mlp) — только свой робот "
                    "(Ant≠G1).\n"
                    "• .py — act(obs)→action: смотреть / оценить, не PPO-resume.\n"
                    "• .onnx Unitree (бандл) — ходьба в G1 демо, не для PPO-resume.\n"
                    "• Положите файлы в models/ или «Импорт файла…».",
                    wrap=720,
                )
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Обновить список", callback=lambda: _refresh_models(), width=150)
                    dpg.add_button(label="Импорт файла…", callback=lambda: do_import_model(), width=140)
                    dpg.add_button(label="Проверить", callback=lambda: do_validate_model(), width=110)
                dpg.add_combo(
                    items=["(нажмите Обновить список)"],
                    tag="models_list",
                    width=640,
                )
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="→ Дообучение",
                        callback=lambda: apply_selected_model_to_resume(from_models_tab=True),
                        width=140,
                    )
                    dpg.add_button(
                        label="→ G1 демо",
                        callback=lambda: apply_model_to_demo(),
                        width=120,
                    )
                    dpg.add_button(
                        label="Открыть models/",
                        callback=lambda: open_folder_os(ensure_library()),
                        width=140,
                    )
                dpg.add_text(state["models_msg"], tag="models_status", wrap=720)

            # ===== Бенч / Jobs =====
            with dpg.tab(label="Бенч / Jobs"):
                dpg.add_text("Throughput и манифесты orchestrate")
                dpg.add_button(
                    label="Быстрый бенчмарк",
                    tag="btn_bench",
                    callback=lambda: do_bench(),
                    width=180,
                )
                with dpg.group(horizontal=True):
                    dpg.add_input_text(
                        label="manifest",
                        default_value=str(default_job_manifest_path()),
                        tag="job_manifest",
                        width=360,
                    )
                    dpg.add_button(
                        label="…",
                        width=40,
                        callback=lambda: pick_file("job_manifest", [".json", ".JSON"]),
                    )
                dpg.add_button(
                    label="Запустить job",
                    tag="btn_job",
                    callback=lambda: do_job(),
                    width=140,
                )
                dpg.add_text(state["bench"], tag="bench_status", wrap=720)

            # ===== Справка / О программе =====
            with dpg.tab(label="Справка"):
                dpg.add_text("С чего начать (защита / демо)", bullet=False)
                dpg.add_text(
                    "1) Выберите робота: Ant, Hopper, Walker2d, HalfCheetah или G1.\n"
                    "2) Обучение: пресет «Быстрый тест» или «Для защиты» → «Обучить».\n"
                    "3) Вкладка G1 демо: политика stand/walk/чекпоинт, Save/Replay NPZ.\n"
                    "4) Модели: «Сохранить в models/» · «Продолжить с итерации» (.pt resume).\n"
                    "5) Оценка / twin — вкладки «Оценка» и «Twin»; бенч — «Бенч / Jobs».\n"
                    "6) Сборка .exe: распакуйте zip целиком; запускайте Launch_Sim_Lab.bat.",
                    wrap=720,
                )
                dpg.add_separator()
                dpg.add_text("Обновления и скачивание")
                dpg.add_text(
                    f"Все Windows-сборки (Sim Lab, G1 Demo, Ant Train):\n{RELEASES_URL}\n"
                    f"Только Sim Lab:\n{SIM_LAB_RELEASE_URL}",
                    wrap=720,
                )
                dpg.add_separator()
                dpg.add_text("Настройки по умолчанию")
                dpg.add_input_text(
                    label="out Ant",
                    default_value=settings.default_out_ant,
                    tag="set_out_ant",
                    width=280,
                )
                dpg.add_input_text(
                    label="out G1",
                    default_value=settings.default_out_g1,
                    tag="set_out_g1",
                    width=280,
                )
                dpg.add_text(
                    "Скорость симуляции задаётся сверху (0.25×…4×). "
                    "G1 — сразу; Ant viewer — при «Смотреть».",
                    wrap=900,
                )
                dpg.add_button(label="Сохранить настройки", callback=lambda: save_ui_settings(), width=180)
                dpg.add_separator()
                info = product_info()
                about = "\n".join(f"{k}: {v}" for k, v in info.items())
                dpg.add_text("О программе")
                dpg.add_text(about, wrap=720)
                dpg.add_text(
                    "Лицензии ассетов G1/Unitree — см. g1_assets и g1_demo/policies/SOURCE.md",
                    wrap=720,
                )

    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main", True)
    _refresh_models()
    _refresh_runs()
    _sync_robot_defaults()
    while dpg.is_dearpygui_running():
        _tick()
        dpg.render_dearpygui_frame()
    g1.stop()
    save_settings(settings)
    dpg.destroy_context()
    return 0
