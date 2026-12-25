# Артефакты бенчмарков

JSON-отчёты генерируются `g1-bench` (этапы 0–1). Тяжёлые логи в git не коммитятся.

Типичные файлы:

- `passport.json` — версии Python, MuJoCo, GPU, git HEAD
- `baseline_cpu.json` — скорость CPU MuJoCo на G1
- `warp_throughput.json` — кривая размер пакета → шаги/с
- `warp_cpu_compare.json` — RMSE траекторий CPU vs Warp
- `stand_balance_gate_thresholds.json` — пороги CPU-eval и ворот (до прогонов)
- `ppo_stage2_campaign.json` — 3 сида PPO + CPU-eval
- `ppo_stand_balance_seed{N}.pt` — чекпоинты PyTorch
- `gate_report.json` — pass/fail ворот этапа 3

Пересобрать бенчмарки:

```bash
python -m g1_bench all --repo-root .
```