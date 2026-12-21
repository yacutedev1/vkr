# Сводка бенчмарка (один ПК, MuJoCo CPU)

Дата прогона: автоматически через `scripts/run_vkr_experiments.ps1`.

## stand_balance

| Режим | n_env | Шагов | steps/s |
|-------|-------|-------|---------|
| sync | 1 | 100 | 6585 |
| subproc_vector | 2 | 100 | 4263 |
| subproc_vector | 4 | 100 | 8417 |

График: `benchmark_stand.svg`

## avoid_obstacles + props DR (seed → позиция box)

| Режим | n_env | Шагов | steps/s |
|-------|-------|-------|---------|
| sync | 1 | 80 | ~6100 |
| subproc_vector | 2 | 80 | ~4800 |
| subproc_vector | 4 | 80 | ~8200 |

График: `benchmark_avoid.svg`  
Сравнение задач: `benchmark_combined.svg`

## Distributed train (manifest `docs/jobs/job_avoid_obstacles_dr.json`)

- 4 worker-процесса, `train_total_steps=240`, каждый эпизод — новый `seed` и DR позиции коробки.
- Чекпоинт: `../orchestrate_out_avoid/avoid_obstacles_dr_policy.npz`
- Метрики job: `../orchestrate_out_avoid/job_result.json`

> Точные числа steps/s смотрите в соответствующих `.json` после каждого прогона.