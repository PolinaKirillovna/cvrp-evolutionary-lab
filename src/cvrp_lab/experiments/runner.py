"""Параллельный запуск экспериментов с возобновлением.

Каждый запуск определяется тройкой (алгоритм, экземпляр, seed) и полностью
воспроизводим. Итог запуска — строка в ``runs.csv`` и прореженная кривая
лучшего значения в ``curves/<алгоритм>.jsonl.gz`` (по одной JSON-строке на
запуск, многочленный gzip). Уже готовые тройки пропускаются, поэтому
прерванный эксперимент продолжается с места остановки.
"""

from __future__ import annotations

import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cvrp_lab.algorithms import run_algorithm
from cvrp_lab.algorithms.adaptive import AdaptiveOnePlusOne
from cvrp_lab.algorithms.quality_diversity import MapElites
from cvrp_lab.course import (
    GreedyInitializedEA,
    GreedyNearestNeighbor,
    OnePlusOneEA,
    OptimizationResult,
    history_values,
    load_named_instance,
)
from cvrp_lab.registry import (
    GREEDY_REFERENCE,
    PROTOTYPE_BLACK_BOX,
    PROTOTYPE_GRAY_BOX,
    spec_by_name,
)

RUNS_COLUMNS = (
    "algorithm",
    "instance",
    "n",
    "seed",
    "budget",
    "evaluations",
    "q_b",
    "elapsed_seconds",
)
CURVE_POINTS = 400
DEFAULT_WORKERS = 6
PLATEAU_RUN = 2  # две подряд точки с равным значением можно сливать


@dataclass(frozen=True)
class RunTask:
    """Одна тройка запуска."""

    algorithm: str
    instance: str
    seed: int
    backend: str = "cpp"
    budget: int | None = None


def thin_curve(history: list[float], points: int = CURVE_POINTS) -> list[tuple[int, float]]:
    """Прореженная кривая лучшего значения: (номер оценки, лучшее значение)."""
    best = float("inf")
    curve: list[tuple[int, float]] = []
    total = len(history)
    step = max(1, total // points)
    for index, value in enumerate(history, start=1):
        if value < best:
            best = value
            curve.append((index, best))
        elif index % step == 0 or index == total:
            curve.append((index, best))
    # Убрать подряд идущие точки с одинаковым значением, кроме первой и последней.
    thinned: list[tuple[int, float]] = []
    for point in curve:
        if len(thinned) >= PLATEAU_RUN and thinned[-1][1] == point[1] == thinned[-2][1]:
            thinned[-1] = point
        else:
            thinned.append(point)
    return thinned


def execute_task(task: RunTask) -> dict[str, Any]:
    """Выполнить один запуск и вернуть строку результата с кривой и следами."""
    instance = load_named_instance(task.instance)
    extras: dict[str, Any] = {}
    if task.algorithm == PROTOTYPE_BLACK_BOX:
        result: OptimizationResult = OnePlusOneEA(
            instance, budget=task.budget, seed=task.seed, backend=task.backend
        ).solve()
    elif task.algorithm == PROTOTYPE_GRAY_BOX:
        result = GreedyInitializedEA(
            instance, budget=task.budget, seed=task.seed, backend=task.backend
        ).solve()
    elif task.algorithm == GREEDY_REFERENCE:
        result = GreedyNearestNeighbor(
            instance, budget=1, seed=task.seed, backend=task.backend
        ).solve()
    else:
        spec = spec_by_name(task.algorithm)
        if spec.factory is None:
            raise ValueError(f"У алгоритма {task.algorithm} нет фабрики")
        algorithm = spec.factory()
        result = run_algorithm(
            instance, algorithm, budget=task.budget, seed=task.seed, backend=task.backend
        )
        if isinstance(algorithm, AdaptiveOnePlusOne):
            trace = algorithm.theta_trace
            step = max(1, len(trace) // CURVE_POINTS)
            extras["theta_trace"] = [
                point for index, point in enumerate(trace) if index % step == 0
            ]
        if isinstance(algorithm, MapElites):
            extras["archive"] = {
                str(cell): cost for cell, (cost, unused_perm) in sorted(algorithm.archive.items())
            }
            extras["archive_trace"] = [
                (snapshot.evaluations, snapshot.filled_cells, snapshot.best_cost)
                for snapshot in algorithm.trace
            ]
    return {
        "algorithm": task.algorithm,
        "instance": task.instance,
        "n": instance.n,
        "seed": task.seed,
        "budget": result.budget,
        "evaluations": result.evaluations,
        "q_b": result.best_cost,
        "elapsed_seconds": round(result.elapsed_seconds, 3),
        "curve": thin_curve(history_values(result)),
        "extras": extras,
    }


def completed_triples(runs_path: Path) -> set[tuple[str, str, int]]:
    """Прочитать уже выполненные тройки из runs.csv."""
    if not runs_path.is_file():
        return set()
    with runs_path.open(newline="", encoding="utf-8") as stream:
        return {
            (row["algorithm"], row["instance"], int(row["seed"])) for row in csv.DictReader(stream)
        }


def append_run_row(runs_path: Path, row: dict[str, Any]) -> None:
    """Дописать строку результата в runs.csv, создав файл при необходимости."""
    new_file = not runs_path.is_file()
    with runs_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RUNS_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({column: row[column] for column in RUNS_COLUMNS})


def append_curve(curves_dir: Path, row: dict[str, Any]) -> None:
    """Дописать кривую запуска в jsonl.gz своего алгоритма."""
    curves_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "instance": row["instance"],
        "seed": row["seed"],
        "curve": row["curve"],
        "extras": row["extras"],
    }
    path = curves_dir / f"{row['algorithm']}.jsonl.gz"
    with gzip.open(path, "at", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_experiment(
    tasks: list[RunTask],
    results_dir: Path,
    workers: int = DEFAULT_WORKERS,
    log: bool = True,
) -> int:
    """Выполнить недостающие запуски параллельно; вернуть их число."""
    results_dir.mkdir(parents=True, exist_ok=True)
    runs_path = results_dir / "runs.csv"
    curves_dir = results_dir / "curves"
    done = completed_triples(runs_path)
    pending = [task for task in tasks if (task.algorithm, task.instance, task.seed) not in done]
    if log:
        print(f"Всего троек: {len(tasks)}; уже готово: {len(done)}; осталось: {len(pending)}")
    if not pending:
        return 0
    finished = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute_task, task): task for task in pending}
        for future in as_completed(futures):
            row = future.result()
            append_run_row(runs_path, row)
            append_curve(curves_dir, row)
            finished += 1
            if log:
                print(
                    f"[{finished}/{len(pending)}] {row['algorithm']} @ {row['instance']} "
                    f"seed={row['seed']} Q_B={row['q_b']:.0f} {row['elapsed_seconds']}с"
                )
    return finished
