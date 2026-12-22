# Standalone Windows builds (`sim_lab`, `g1_demo`, `ant_train`)

## `sim_lab` (рекомендуется)

Единый onedir: обучение Ant/G1, G1 демо, twin, модели, бенч.

```bat
scripts\build_sim_lab_windows_exe.bat
```

```
dist\
  Launch_Sim_Lab.bat
  sim_lab\
    sim_lab.exe
    _internal\
```

Три шага после распаковки: `Launch_Sim_Lab.bat` → «Сценарий защиты» → при необходимости вкладка «G1 демо» / «Twin».

| File | Role |
|---|---|
| `sim_lab_entry.py` | Frozen entry (`ui` по умолчанию) |
| `sim_lab.spec` | ant_assets + g1_assets + torch + dearpygui + onnxruntime |

## `g1_demo`

PyInstaller **onedir** bundle: one folder with `g1_demo.exe`, MuJoCo native libs, and G1 MJCF/meshes. End users do **not** need Python.

## Why onedir (not onefile)

MuJoCo loads DLLs and `plugin/` shared libraries by filesystem path. onefile extracts to a temp dir and is brittle on Windows; onedir keeps a stable layout next to the exe. A single `Launch_G1_Demo.bat` shortcut sits beside the folder.

## Build (Windows only for a `.exe`)

Prerequisites on the **builder** machine:

- Windows 10/11 x64
- Python 3.10+ (`py` or `python` on PATH)

One command from the repo root:

```bat
scripts\build_windows_exe.bat
```

or:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows_exe.ps1
```

Optional: `-Clean` recreates `.venv-build`; `-SkipInstall` reuses an already-prepared venv.

What the script does:

1. Creates `.venv-build`
2. `pip install ".[demo]" pyinstaller` (non-editable, so package data is in site-packages).
   `demo` extras pull `onnxruntime` — required for Unitree walk/jump in the frozen UI.
3. Runs `PyInstaller packaging\g1_demo.spec` (bundles `g1_demo/policies/**` + onnxruntime)
4. Writes `dist\Launch_G1_Demo.bat`

Outputs:

```
dist\
  Launch_G1_Demo.bat
  g1_demo\
    g1_demo.exe
    _internal\          # DLLs, plugins, g1_assets XML/STL, …
```

Smoke test:

```bat
dist\g1_demo\g1_demo.exe --mode snapshot -o dist\smoke.png
```

## CI (GitHub Actions)

Workflow [`.github/workflows/build-windows-exe.yml`](../.github/workflows/build-windows-exe.yml) builds the same onedir on `windows-latest` and uploads `g1_demo_windows_onedir.zip` as an Actions artifact (`g1_demo_windows_onedir-py3.11` / `…-py3.12`). Triggers: push to `main`, pull requests (packaging-related paths), and `workflow_dispatch`. See the main README section «Скачать готовый zip из GitHub Actions». Do not commit `dist/` or `build/`.

## Distribute to colleagues

1. Zip `dist\g1_demo` (include `_internal` entirely), or download the CI artifact above.
2. Optionally add `dist\Launch_G1_Demo.bat` next to the zip contents so double-click works after unpack.
3. Send the zip (USB / shared drive / release asset). Recipients **must extract** the archive, then run — no pip, no venv, no Python install.

Do **not** open the zip in Explorer and launch `g1_demo.exe` from inside it. Windows shows a virtual `…\something.zip\g1_demo\…` path; MuJoCo cannot load MJCF/meshes there (`ParseXML: No provider found`). The frozen binary detects this and exits with a clear RU/EN message. `Launch_G1_Demo.bat` also reminds recipients to extract first.

Do not ship only `g1_demo.exe` without `_internal`.

## Files

| File | Role |
|---|---|
| `g1_demo_entry.py` | Frozen entry (`freeze_support` for the dearpygui panel process) |
| `g1_demo.spec` | Analysis/COLLECT: `g1_assets` data + mujoco/dearpygui/glfw |

## Linux/mac note

The same spec can produce a native binary for smoke-testing packaging (e.g. `--mode snapshot`). That artifact is **not** a Windows `.exe` and cannot be handed to Windows users.

---

## `ant_train` (Ant PPO + MuJoCo viewer)

PyInstaller **onedir** with **CPU PyTorch**, `ant_assets/ant.xml`, MuJoCo, **dearpygui** control panel. No ONNX / G1 assets.

### Build

```bat
scripts\build_ant_windows_exe.bat
```

or:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_ant_windows_exe.ps1
```

Uses `.venv-build-ant`, installs `torch` (CPU wheel) + `".[ppo]"` + `dearpygui` + PyInstaller.
Double-click / no args → `--panel` (timesteps, lr, train, live viewer, watch).

Outputs:

```
dist\
  Launch_Ant_Train.bat
  ant_train\
    ant_train.exe
    _internal\
```

Examples (after unpack):

```bat
ant_train.exe --timesteps 80000 --envs 4 --view live --view-every 5
ant_train.exe --watch ant_train_out\ant_ppo.pt
```

Headless smoke:

```bat
ant_train.exe --timesteps 512 --envs 1 --steps-per-rollout 32 --out ant_smoke_out
```

### CI

Same workflow [`.github/workflows/build-windows-exe.yml`](../.github/workflows/build-windows-exe.yml), job **`ant_train`**, artifact `ant_train_windows_onedir-py3.11` / `…-py3.12`.

| File | Role |
|---|---|
| `ant_train_entry.py` | Entry (`freeze_support` for vector env workers) |
| `ant_train.spec` | Analysis/COLLECT: ant_assets + mujoco + torch |
