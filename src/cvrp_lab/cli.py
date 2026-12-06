"""Командный интерфейс лабораторной: python -m cvrp_lab <команда>."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from cvrp_lab.analysis.report_assets import build_assets
from cvrp_lab.experiments.instance_selection import write_instances_config
from cvrp_lab.experiments.runner import RunTask, execute_task, run_experiment
from cvrp_lab.experiments.tuning import run_tuning, summarize_tuning

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results"
SMOKE_BUDGET = 500
SMOKE_SEED = 2026
TIMING_SEED = 7


def load_yaml(path: Path) -> dict[str, Any]:
    """Прочитать YAML-файл конфигурации."""
    with path.open(encoding="utf-8") as stream:
        content: dict[str, Any] = yaml.safe_load(stream)
    return content


def load_instance_names(group: str) -> list[str]:
    """Имена экземпляров выбранной группы из configs/instances.json."""
    payload = json.loads((CONFIGS_DIR / "instances.json").read_text(encoding="utf-8"))
    names: list[str] = list(payload[group])
    return names


def experiment_tasks(limit_algorithms: list[str] | None = None) -> list[RunTask]:
    """Полный список троек итогового эксперимента."""
    config = load_yaml(CONFIGS_DIR / "experiments.yaml")
    algorithms: list[str] = list(config["algorithms"])
    if limit_algorithms:
        algorithms = [name for name in algorithms if name in limit_algorithms]
    seeds: list[int] = list(config["seeds"])
    backend: str = str(config["backend"])
    instances = load_instance_names("test")
    return [
        RunTask(algorithm=name, instance=instance, seed=seed, backend=backend)
        for name in algorithms
        for instance in instances
        for seed in seeds
    ]


def command_smoke(args: argparse.Namespace) -> int:
    """Быстрый прогон всех алгоритмов на двух малых экземплярах."""
    config = load_yaml(CONFIGS_DIR / "experiments.yaml")
    instances = sorted(load_instance_names("test"))[:2]
    failures = 0
    for name in config["algorithms"]:
        for instance in instances:
            task = RunTask(
                algorithm=str(name),
                instance=instance,
                seed=SMOKE_SEED,
                backend=str(args.backend),
                budget=SMOKE_BUDGET if name != "greedy-nearest-neighbor" else 1,
            )
            row = execute_task(task)
            expected = 1 if name == "greedy-nearest-neighbor" else SMOKE_BUDGET
            ok = row["evaluations"] == expected
            failures += 0 if ok else 1
            print(
                f"{name:24s} {instance:12s} Q_B={row['q_b']:9.0f} "
                f"оценок={row['evaluations']:5d} {'ok' if ok else 'ОШИБКА'}"
            )
    return 1 if failures else 0


def command_timing(args: argparse.Namespace) -> int:
    """Замерить время одного запуска каждого алгоритма на трёх размерах."""
    config = load_yaml(CONFIGS_DIR / "experiments.yaml")
    test_sizes = json.loads((CONFIGS_DIR / "instances.json").read_text(encoding="utf-8"))["test"]
    ordered = sorted(test_sizes.items(), key=lambda item: item[1])
    chosen = [ordered[0][0], ordered[len(ordered) // 2][0], ordered[-1][0]]
    rows: list[dict[str, Any]] = []
    for name in config["algorithms"]:
        for instance in chosen:
            started = time.perf_counter()
            execute_task(
                RunTask(
                    algorithm=str(name),
                    instance=instance,
                    seed=TIMING_SEED,
                    backend=str(args.backend),
                )
            )
            elapsed = time.perf_counter() - started
            rows.append({"algorithm": name, "instance": instance, "seconds": round(elapsed, 2)})
            print(f"{name:24s} {instance:12s} {elapsed:8.2f} с")
    out = RESULTS_DIR / "raw" / "timing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def command_run(args: argparse.Namespace) -> int:
    """Выполнить итоговый эксперимент с возобновлением."""
    tasks = experiment_tasks(args.algorithms)
    run_experiment(tasks, RESULTS_DIR / "raw", workers=args.workers)
    return 0


def command_tune(args: argparse.Namespace) -> int:
    """Выполнить настройку гиперпараметров и напечатать победителей."""
    csv_path = run_tuning(RESULTS_DIR / "tuning", workers=args.workers)
    winners = summarize_tuning(csv_path)
    summary_path = RESULTS_DIR / "tuning" / "winners.json"
    summary_path.write_text(
        json.dumps(winners, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for family, winner in sorted(winners.items()):
        print(f"{family:16s} score={winner['score']:.4f} params={winner['params']}")
    return 0


def command_analyze(unused_args: argparse.Namespace) -> int:
    """Построить таблицы и рисунки отчёта из сырых результатов."""
    aggregates = build_assets(REPO_ROOT)
    for key, values in sorted(aggregates.items()):
        print(
            f"{key:28s} p={values['wilcoxon_p']:.4g} "
            f"улучшение={values['median_improvement_percent']:+.2f}% "
            f"знач={values['significant_instances']}/10"
        )
    return 0


def command_select_instances(unused_args: argparse.Namespace) -> int:
    """Повторить детерминированный выбор экземпляров."""
    split = write_instances_config(CONFIGS_DIR / "instances.json")
    print("Тестовые:", ", ".join(split.test))
    print("Тренировочные:", ", ".join(split.training))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Разобрать аргументы и выполнить команду."""
    parser = argparse.ArgumentParser(prog="cvrp_lab", description="Эксперименты лабораторной")
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser("smoke", help="быстрый прогон всех алгоритмов")
    smoke.add_argument("--backend", default="cpp", choices=("cpp", "python"))
    smoke.set_defaults(handler=command_smoke)

    timing = subparsers.add_parser("timing", help="замер времени запусков")
    timing.add_argument("--backend", default="cpp", choices=("cpp", "python"))
    timing.set_defaults(handler=command_timing)

    run = subparsers.add_parser("run", help="итоговый эксперимент")
    run.add_argument("--workers", type=int, default=6)
    run.add_argument("--algorithms", nargs="*", default=None)
    run.set_defaults(handler=command_run)

    select = subparsers.add_parser("select-instances", help="выбор экземпляров")
    select.set_defaults(handler=command_select_instances)

    tune = subparsers.add_parser("tune", help="настройка гиперпараметров")
    tune.add_argument("--workers", type=int, default=6)
    tune.set_defaults(handler=command_tune)

    analyze = subparsers.add_parser("analyze", help="таблицы и рисунки отчёта")
    analyze.set_defaults(handler=command_analyze)

    args = parser.parse_args(argv)
    handler = args.handler
    result: int = handler(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
