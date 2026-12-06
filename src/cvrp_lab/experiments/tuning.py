"""Настройка гиперпараметров на тренировочных экземплярах.

Протокол: для каждого алгоритма задано небольшое пространство конфигураций
(полный перебор сетки); каждая конфигурация оценивается на четырёх
тренировочных экземплярах разного размера по трём seed. Итоговый балл
конфигурации — среднее по экземплярам отношение её среднего Q_B к лучшему
среднему Q_B среди конфигураций того же алгоритма на том же экземпляре
(меньше — лучше, минимум равен единице). Побеждает конфигурация с
наименьшим баллом.

Тренировочные экземпляры и seed настройки не пересекаются с тестовыми.
Затраты на настройку не входят в бюджет итоговых запусков и фиксируются в
results/tuning/.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cvrp_lab.algorithms import run_algorithm
from cvrp_lab.algorithms.adaptive import AdaptiveConfig, AdaptiveOnePlusOne
from cvrp_lab.algorithms.annealing import AnnealingConfig, SimulatedAnnealing
from cvrp_lab.algorithms.base import AnyAlgorithm
from cvrp_lab.algorithms.blackbox_best import LahcConfig, LateAcceptanceHillClimbing
from cvrp_lab.algorithms.eda import EdaConfig, EdaModel, HistogramEda
from cvrp_lab.algorithms.graybox_best import GrayBoxConfig, GuidedGrayBoxSearch
from cvrp_lab.algorithms.nonelitist import CommaSelectionConfig, CommaSelectionEA
from cvrp_lab.algorithms.quality_diversity import MapElites, MapElitesConfig
from cvrp_lab.course import load_named_instance
from cvrp_lab.operators import Insertion, Inversion, MutationOperator, OperatorMix, OrOpt

TUNING_INSTANCES = ("X-n148-k46", "X-n237-k14", "X-n294-k50", "X-n480-k70")
TUNING_SEEDS = (11, 12, 13)
DEFAULT_WORKERS = 6


def mix_default() -> MutationOperator:
    """Смесь прототипного стиля: инверсия, вставка, or-opt поровну."""
    return OperatorMix(
        operators=(Inversion(), Insertion(), OrOpt()),
        weights=(1.0, 1.0, 1.0),
    )


def mix_local(long_weight: float = 0.2, cap: int = 16) -> MutationOperator:
    """Локальная смесь с редкой длинной инверсией."""
    return OperatorMix(
        operators=(Insertion(), OrOpt(), Inversion(max_length=cap), Inversion()),
        weights=(1.0, 1.0, 1.0, long_weight),
    )


def build_candidate(key: str, params: dict[str, Any]) -> AnyAlgorithm:
    """Создать алгоритм по имени семейства и параметрам конфигурации."""
    if key == "comma-ea":
        operator = mix_local() if params["mix"] == "local" else mix_default()
        return CommaSelectionEA(
            CommaSelectionConfig(
                mu=int(params["mu"]), lambda_size=int(params["lambda_size"]), operator=operator
            )
        )
    if key == "annealing":
        operator = mix_local() if params["mix"] == "local" else mix_default()
        return SimulatedAnnealing(
            AnnealingConfig(
                initial_acceptance=float(params["initial_acceptance"]),
                end_ratio=float(params["end_ratio"]),
                operator=operator,
            )
        )
    if key == "adaptive-ea":
        return AdaptiveOnePlusOne(
            AdaptiveConfig(
                initial_theta=float(params["initial_theta"]),
                success_factor=float(params["success_factor"]),
                theta_max_fraction=float(params["theta_max_fraction"]),
            )
        )
    if key == "fixed-theta":
        return AdaptiveOnePlusOne(
            AdaptiveConfig(
                initial_theta=float(params["theta"]),
                adapt=False,
            )
        )
    if key == "eda":
        return HistogramEda(
            EdaConfig(
                model=EdaModel(params["model"]),
                population_size=int(params["population_size"]),
                segment_cap=int(params["segment_cap"]),
            )
        )
    if key == "map-elites":
        operator = mix_local() if params["mix"] == "local" else mix_default()
        return MapElites(
            MapElitesConfig(initial_solutions=int(params["initial_solutions"]), operator=operator)
        )
    if key == "lahc":
        return LateAcceptanceHillClimbing(
            LahcConfig(
                history_length=int(params["history_length"]),
                operator=mix_local(long_weight=float(params["long_weight"])),
                restart_patience_factor=(
                    None if params["patience"] is None else int(params["patience"])
                ),
            )
        )
    if key == "guided-graybox":
        return GuidedGrayBoxSearch(
            GrayBoxConfig(
                neighbors=int(params["neighbors"]),
                history_length=int(params["history_length"]),
                move_weights=tuple(float(weight) for weight in params["move_weights"]),  # type: ignore[arg-type]
                restart_patience_factor=(
                    None if params["patience"] is None else int(params["patience"])
                ),
            )
        )
    raise KeyError(f"Неизвестное семейство конфигураций: {key}")


def candidate_grid() -> list[tuple[str, dict[str, Any]]]:
    """Полный список конфигураций настройки."""
    grid: list[tuple[str, dict[str, Any]]] = []
    for mu, lambda_size in ((1, 4), (1, 8), (2, 10), (4, 16)):
        for mix in ("default", "local"):
            grid.append(("comma-ea", {"mu": mu, "lambda_size": lambda_size, "mix": mix}))
    for initial_acceptance in (0.3, 0.5):
        for end_ratio in (1e-2, 1e-3, 1e-4):
            for mix in ("default", "local"):
                grid.append(
                    (
                        "annealing",
                        {
                            "initial_acceptance": initial_acceptance,
                            "end_ratio": end_ratio,
                            "mix": mix,
                        },
                    )
                )
    for initial_theta in (1.0, 2.0):
        for success_factor in (1.2, 1.5, 2.0):
            for theta_max_fraction in (0.1, 0.25):
                grid.append(
                    (
                        "adaptive-ea",
                        {
                            "initial_theta": initial_theta,
                            "success_factor": success_factor,
                            "theta_max_fraction": theta_max_fraction,
                        },
                    )
                )
    for theta in (1.0, 2.0, 3.0, 5.0, 8.0):
        grid.append(("fixed-theta", {"theta": theta}))
    for model in ("edge", "node"):
        for population_size in (10, 20, 40):
            for segment_cap in (30, 60):
                grid.append(
                    (
                        "eda",
                        {
                            "model": model,
                            "population_size": population_size,
                            "segment_cap": segment_cap,
                        },
                    )
                )
    for mix in ("default", "local"):
        for initial_solutions in (10, 30):
            grid.append(("map-elites", {"mix": mix, "initial_solutions": initial_solutions}))
    for history_length in (1, 2, 5):
        for patience in (None, 10):
            for long_weight in (0.2, 0.5):
                grid.append(
                    (
                        "lahc",
                        {
                            "history_length": history_length,
                            "patience": patience,
                            "long_weight": long_weight,
                        },
                    )
                )
    for neighbors in (8, 12, 16):
        for move_weights in ((1.0, 1.0, 0.5), (1.0, 1.0, 1.0)):
            for patience in (None, 10):
                grid.append(
                    (
                        "guided-graybox",
                        {
                            "neighbors": neighbors,
                            "history_length": 1,
                            "move_weights": move_weights,
                            "patience": patience,
                        },
                    )
                )
    return grid


@dataclass(frozen=True)
class TuningTask:
    """Одна оценка конфигурации на экземпляре и seed."""

    key: str
    params_json: str
    instance: str
    seed: int


def execute_tuning_task(task: TuningTask) -> dict[str, Any]:
    """Выполнить один настроечный запуск."""
    params: dict[str, Any] = json.loads(task.params_json)
    algorithm = build_candidate(task.key, params)
    instance = load_named_instance(task.instance)
    result = run_algorithm(instance, algorithm, seed=task.seed)
    return {
        "family": task.key,
        "params": task.params_json,
        "instance": task.instance,
        "seed": task.seed,
        "q_b": result.best_cost,
        "elapsed_seconds": round(result.elapsed_seconds, 3),
    }


def run_tuning(results_dir: Path, workers: int = DEFAULT_WORKERS, log: bool = True) -> Path:
    """Выполнить недостающие настроечные запуски и вернуть путь к CSV."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "tuning.csv"
    columns: list[str] = ["family", "params", "instance", "seed", "q_b", "elapsed_seconds"]
    done: set[tuple[str, str, str, int]] = set()
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as stream:
            done = {
                (row["family"], row["params"], row["instance"], int(row["seed"]))
                for row in csv.DictReader(stream)
            }
    tasks = [
        TuningTask(
            key=key, params_json=json.dumps(params, sort_keys=True), instance=instance, seed=seed
        )
        for key, params in candidate_grid()
        for instance in TUNING_INSTANCES
        for seed in TUNING_SEEDS
    ]
    pending = [
        task for task in tasks if (task.key, task.params_json, task.instance, task.seed) not in done
    ]
    if log:
        print(f"Настроечных запусков: {len(tasks)}; осталось: {len(pending)}")
    if pending:
        new_file = not csv_path.is_file()
        with (
            csv_path.open("a", newline="", encoding="utf-8") as stream,
            ProcessPoolExecutor(max_workers=workers) as pool,
        ):
            writer = csv.DictWriter(stream, fieldnames=columns)
            if new_file:
                writer.writeheader()
            futures = [pool.submit(execute_tuning_task, task) for task in pending]
            for index, future in enumerate(as_completed(futures), start=1):
                writer.writerow(future.result())
                stream.flush()
                if log and index % 50 == 0:
                    print(f"...выполнено {index}/{len(pending)}")
    return csv_path


def summarize_tuning(csv_path: Path) -> dict[str, dict[str, Any]]:
    """Свести результаты: лучшая конфигурация каждого семейства."""
    rows: list[dict[str, str]] = []
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_config: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        key = (row["family"], row["params"], row["instance"])
        by_config.setdefault(key, []).append(float(row["q_b"]))
    config_instance_mean = {key: sum(values) / len(values) for key, values in by_config.items()}
    best_mean: dict[tuple[str, str], float] = {}
    for (family, unused_params, instance), mean in config_instance_mean.items():
        pair = (family, instance)
        if pair not in best_mean or mean < best_mean[pair]:
            best_mean[pair] = mean
    scores: dict[tuple[str, str], list[float]] = {}
    for (family, params, instance), mean in config_instance_mean.items():
        scores.setdefault((family, params), []).append(mean / best_mean[(family, instance)])
    winners: dict[str, dict[str, Any]] = {}
    for (family, params), ratios in scores.items():
        score = sum(ratios) / len(ratios)
        incumbent = winners.get(family)
        if incumbent is None or score < incumbent["score"]:
            winners[family] = {"params": json.loads(params), "score": round(score, 5)}
    return winners
