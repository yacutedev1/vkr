"""Панель управления Ant PPO (dearpygui): параметры, старт/стоп, просмотр."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from ant_assets.runtime import is_frozen
from ant_env import ACTION_DIM, OBSERVATION_DIM
from ant_train.train import PPOConfig, train_ppo
from ant_train.viewer import watch_checkpoint

# Иначе кириллица в dearpygui рисуется как «????».
_CYRILLIC_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/tahoma.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
)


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


def run_panel() -> int:
    try:
        import dearpygui.dearpygui as dpg
    except ImportError:
        print(
            "Нужен dearpygui: pip install dearpygui\n"
            "или: pip install -e \".[demo,ppo]\"",
            file=sys.stderr,
        )
        return 2

    state: dict[str, Any] = {
        "busy": False,
        "stop": False,
        "status": "готово — задайте параметры и нажмите «Обучить»",
    }
    lock = threading.Lock()

    def _set_status(text: str) -> None:
        with lock:
            state["status"] = text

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

    def _cfg_from_ui() -> PPOConfig:
        out = Path(str(dpg.get_value("out_dir") or "ant_train_out"))
        n_envs = max(1, _read_int("n_envs", 1))
        if is_frozen() and n_envs > 1:
            n_envs = 1
        return PPOConfig(
            total_timesteps=max(256, _read_int("timesteps", 50_000)),
            n_envs=n_envs,
            n_steps=max(32, _read_int("n_steps", 256)),
            lr=max(1e-6, _read_float("lr", 3e-4)),
            seed=_read_int("seed", 0),
            log_dir=out,
            checkpoint=out / "ant_ppo.pt",
        )

    def _on_update(info: dict[str, Any]) -> None:
        pct = 100.0 * float(info["timesteps"]) / max(1, float(info["total_timesteps"]))
        _set_status(
            f"обучение… update={info['update']}  "
            f"steps={info['timesteps']}/{info['total_timesteps']} ({pct:.0f}%)  "
            f"episodes={info['episodes']}  "
            f"mean_return={info['mean_ep_return']:.1f}  "
            f"best={info['best_return']:.1f}"
        )

    def _train_worker(*, view_live: bool) -> None:
        try:
            cfg = _cfg_from_ui()
            view_every = _read_int("view_every", 0)
            modes: set[str] = set()
            if view_live and view_every > 0:
                modes.add("live")
            _set_status(
                f"старт: timesteps={cfg.total_timesteps} envs={cfg.n_envs} "
                f"lr={cfg.lr} out={cfg.log_dir}"
            )
            path = train_ppo(
                cfg,
                view_modes=modes,
                view_every=view_every if modes else 0,
                on_update=_on_update,
                should_stop=lambda: bool(state["stop"]),
            )
            curve = cfg.log_dir / "learning_curve.svg"
            log_txt = cfg.log_dir / "train_log.txt"
            report = cfg.log_dir / "train_report.txt"
            _set_status(
                f"готово: {path.name}  log={log_txt.name}  report={report.name}  "
                f"curve={curve.name} — кнопки «Лог TXT» / «Папка»"
            )
        except Exception as exc:  # noqa: BLE001 — показать в UI
            _set_status(f"ошибка: {exc}\n{traceback.format_exc()[-400:]}")
        finally:
            with lock:
                state["busy"] = False
                state["stop"] = False

    def start_train(view_live: bool = False) -> None:
        with lock:
            if state["busy"]:
                _set_status("уже идёт обучение — сначала «Стоп»")
                return
            state["busy"] = True
            state["stop"] = False
        threading.Thread(
            target=_train_worker,
            kwargs={"view_live": view_live},
            daemon=True,
            name="ant-train-ui",
        ).start()

    def stop_train() -> None:
        with lock:
            state["stop"] = True
        _set_status("остановка после текущего PPO update…")

    def watch_best() -> None:
        with lock:
            if state["busy"]:
                _set_status("дождитесь конца обучения или нажмите «Стоп»")
                return
        ckpt = Path(str(dpg.get_value("out_dir") or "ant_train_out")) / "ant_ppo.pt"
        if not ckpt.is_file():
            _set_status(f"нет чекпоинта: {ckpt} — сначала обучите")
            return

        def _run() -> None:
            with lock:
                state["busy"] = True
            try:
                _set_status(f"viewer: {ckpt} (закройте окно MuJoCo)")
                watch_checkpoint(
                    str(ckpt),
                    obs_dim=OBSERVATION_DIM,
                    act_dim=ACTION_DIM,
                )
                _set_status("viewer закрыт")
            except Exception as exc:  # noqa: BLE001
                _set_status(f"ошибка viewer: {exc}")
            finally:
                with lock:
                    state["busy"] = False

        threading.Thread(target=_run, daemon=True, name="ant-watch").start()

    def _open_path(path: Path) -> None:
        if not path.exists():
            _set_status(f"нет файла: {path}")
            return
        try:
            if sys.platform == "win32":
                subprocess.Popen(  # noqa: S603
                    ["cmd", "/c", "start", "", str(path.resolve())],
                    shell=False,
                )
            else:
                subprocess.Popen(["xdg-open", str(path)])  # noqa: S603
            _set_status(f"открыт {path.resolve()}")
        except OSError as exc:
            _set_status(f"не удалось открыть: {exc}")

    def open_curve() -> None:
        _open_path(Path(str(dpg.get_value("out_dir") or "ant_train_out")) / "learning_curve.svg")

    def open_log_txt() -> None:
        out = Path(str(dpg.get_value("out_dir") or "ant_train_out"))
        for name in ("train_log.txt", "train_report.txt"):
            p = out / name
            if p.is_file():
                _open_path(p)
                return
        _set_status(f"нет TXT-лога в {out} — сначала обучите")

    def open_out_folder() -> None:
        out = Path(str(dpg.get_value("out_dir") or "ant_train_out"))
        out.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer", str(out.resolve())])  # noqa: S603
            else:
                subprocess.Popen(["xdg-open", str(out.resolve())])  # noqa: S603
            _set_status(f"папка логов: {out.resolve()}")
        except OSError as exc:
            _set_status(f"не удалось открыть папку: {exc}")

    def copy_logs_to_downloads() -> None:
        """Скопировать TXT/CSV/SVG в Загрузки — удобно «скачать»."""
        out = Path(str(dpg.get_value("out_dir") or "ant_train_out"))
        downloads = Path.home() / "Downloads"
        if not downloads.is_dir():
            downloads = Path.home() / "Загрузки"
        if not downloads.is_dir():
            _set_status("папка Downloads/Загрузки не найдена")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = downloads / f"ant_train_logs_{stamp}"
        dest.mkdir(parents=True, exist_ok=True)
        copied = 0
        for name in (
            "train_log.txt",
            "train_report.txt",
            "train_log.csv",
            "learning_curve.svg",
            "summary.json",
        ):
            src = out / name
            if src.is_file():
                shutil.copy2(src, dest / name)
                copied += 1
        if copied == 0:
            _set_status(f"нечего копировать из {out}")
            return
        try:
            if sys.platform == "win32":
                subprocess.Popen(["explorer", str(dest)])  # noqa: S603
        except OSError:
            pass
        _set_status(f"скопировано {copied} файл(ов) → {dest}")

    def _tick() -> None:
        with lock:
            text = state["status"]
        if dpg.does_item_exist("status_label"):
            dpg.set_value("status_label", text)

    def apply_preset_defense() -> None:
        """Пресет под защиту: дольше, без live (быстрее), отдельная папка."""
        dpg.set_value("timesteps", 200_000)
        dpg.set_value("n_envs", 1)
        dpg.set_value("n_steps", 256)
        dpg.set_value("lr", 3e-4)
        dpg.set_value("seed", 0)
        dpg.set_value("view_every", 0)
        dpg.set_value("out_dir", "ant_train_defense")
        _set_status(
            "пресет «для защиты»: 200k steps, viewer=0, out=ant_train_defense — нажмите «Обучить»"
        )

    def apply_preset_quick() -> None:
        dpg.set_value("timesteps", 30_000)
        dpg.set_value("n_envs", 1)
        dpg.set_value("n_steps", 256)
        dpg.set_value("lr", 3e-4)
        dpg.set_value("view_every", 10)
        dpg.set_value("out_dir", "ant_train_quick")
        _set_status("пресет «быстрый»: 30k + live каждые 10 — нажмите «Обучить + live viewer»")

    dpg.create_context()
    _bind_cyrillic_font(dpg)
    dpg.create_viewport(title="Ant PPO", width=580, height=620)
    with dpg.window(label="Ant PPO — обучение и просмотр", tag="main", width=560, height=600):
        dpg.add_text("Параметры (меняйте до старта обучения)")
        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Пресет: для защиты",
                callback=lambda: apply_preset_defense(),
                width=160,
            )
            dpg.add_button(
                label="Пресет: быстрый",
                callback=lambda: apply_preset_quick(),
                width=140,
            )
        dpg.add_input_int(label="timesteps", default_value=200_000, tag="timesteps", width=220)
        dpg.add_input_int(label="envs (в exe = 1)", default_value=1, tag="n_envs", width=220)
        dpg.add_input_int(label="steps/rollout", default_value=256, tag="n_steps", width=220)
        dpg.add_input_float(
            label="learning rate",
            default_value=3e-4,
            tag="lr",
            width=220,
            format="%.6f",
        )
        dpg.add_input_int(label="seed", default_value=0, tag="seed", width=220)
        dpg.add_input_int(
            label="viewer каждые N updates (0=выкл)",
            default_value=0,
            tag="view_every",
            width=220,
        )
        dpg.add_input_text(label="папка out", default_value="ant_train_defense", tag="out_dir")
        dpg.add_spacer(height=8)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Обучить", callback=lambda: start_train(False), width=120)
            dpg.add_button(
                label="Обучить + live viewer",
                callback=lambda: start_train(True),
                width=180,
            )
            dpg.add_button(label="Стоп", callback=lambda: stop_train(), width=80)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Смотреть чекпоинт", callback=lambda: watch_best(), width=160)
            dpg.add_button(label="График SVG", callback=lambda: open_curve(), width=110)
        with dpg.group(horizontal=True):
            dpg.add_button(label="Лог TXT", callback=lambda: open_log_txt(), width=100)
            dpg.add_button(label="Папка логов", callback=lambda: open_out_folder(), width=120)
            dpg.add_button(
                label="Скачать в Загрузки",
                callback=lambda: copy_logs_to_downloads(),
                width=160,
            )
        dpg.add_spacer(height=10)
        dpg.add_text("Статус:")
        dpg.add_text(state["status"], tag="status_label", wrap=500)
        dpg.add_text(
            "Логи: ant_train_out/train_log.txt и train_report.txt. "
            "Live viewer — закройте окно MuJoCo, чтобы продолжить обучение.",
            wrap=500,
        )

    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main", True)
    while dpg.is_dearpygui_running():
        _tick()
        dpg.render_dearpygui_frame()
    dpg.destroy_context()
    return 0
