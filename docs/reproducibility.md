# Воспроизводимость

## Окружение

- macOS или Linux, Python 3.12, компилятор C++17.
- Версии пакетов фиксируются при `make setup`; ключевые: numpy >= 1.26,
  scipy >= 1.11, matplotlib >= 3.8, pyyaml >= 6.0.
- Все команды ниже выполняются из корня репозитория; `PYTHON` — путь к
  интерпретатору окружения (по умолчанию
  `/opt/anaconda3/envs/cvrp-lab/bin/python`).

## Полная цепочка команд

```bash
conda create -y -n cvrp-lab python=3.12
make setup   PYTHON=/opt/anaconda3/envs/cvrp-lab/bin/python
make lint    PYTHON=...
make test    PYTHON=...   # ~30 с
make smoke   PYTHON=...   # ~2 мин: все алгоритмы на 2 экземплярах, малый бюджет
make tune    PYTHON=...   # ~1 ч на 6 процессах; возобновляемо
make experiments PYTHON=...  # основной прогон; возобновляемо
make analysis PYTHON=...  # таблицы в report/tables, рисунки в report/figures
make report               # report/build/report.pdf -> report.pdf
```

Одна команда: `make all` (предупреждение: полный цикл занимает несколько
часов).

## Данные и seed

- Выбор экземпляров: seed 20262027, скрипт
  `python -m cvrp_lab select-instances`, результат в
  `configs/instances.json`. 100 экземпляров сортируются по n, делятся на
  5 групп по 20; из каждой группы случайно берутся 2 тестовых и 2
  тренировочных.
- Тестовые экземпляры (n): X-n162-k11 (161), X-n167-k10 (166),
  X-n266-k58 (265), X-n275-k28 (274), X-n298-k31 (297), X-n308-k13 (307),
  X-n513-k21 (512), X-n573-k30 (572), X-n749-k98 (748), X-n766-k71 (765).
- Итоговые запуски: seed 101-120 (20 независимых запусков) для каждого
  алгоритма на каждом тестовом экземпляре, бюджет 100n, бэкенд cpp.
- Настройка: тренировочные экземпляры X-n148-k46, X-n237-k14,
  X-n294-k50, X-n480-k70; seed 11-13; сетки конфигураций — в
  `src/cvrp_lab/experiments/tuning.py`; журнал — `results/tuning/tuning.csv`,
  победители — `results/tuning/winners.json`.
- BKS: `configs/bks.json` (CVRPLIB, проверено 2026-12-06).

## Как воспроизводится отдельный запуск

Каждый запуск определяется тройкой (алгоритм, экземпляр, seed):

```bash
python - <<'PY'
from cvrp_lab.course import load_named_instance
from cvrp_lab.registry import spec_by_name
from cvrp_lab.algorithms import run_algorithm

spec = spec_by_name("lahc")
result = run_algorithm(load_named_instance("X-n298-k31"), spec.factory(), seed=101)
print(result.best_cost, result.evaluations)
PY
```

Значение `best_cost` совпадает со строкой в `results/raw/runs.csv` с тем
же алгоритмом, экземпляром и seed; история оценок идентична вплоть до
каждой оценки (бэкенды cpp и python дают одинаковую приспособленность).
