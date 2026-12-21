# Артефакты экспериментов ВКР

Сгенерировать заново:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_vkr_experiments.ps1
```

| Файл | Содержание |
|------|------------|
| `benchmark_stand.json` / `.svg` | throughput стойки (sync vs vector) |
| `benchmark_avoid.json` / `.svg` | throughput обхода с props DR |
| `benchmark_combined.svg` | сравнение двух задач |
| `../orchestrate_out_avoid/` | distributed train avoid + чекпоинт |

Manifest обхода: `docs/jobs/job_avoid_obstacles_dr.json`.