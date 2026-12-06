"""Сборка всех таблиц и рисунков отчёта из сырых результатов.

Запускается командой ``python -m cvrp_lab analyze``. Ни одно число в
отчёте не вводится руками: таблицы пишутся в ``report/tables``, рисунки —
в ``report/figures``, сводные данные — в ``results/processed``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median
from typing import Any

from cvrp_lab.analysis.figures import (
    convergence_figure,
    grouped_boxplot,
    qd_archive_figure,
    qd_fill_figure,
    runs_to_values,
    theta_dynamics_figure,
)
from cvrp_lab.analysis.loading import CurveRecord, RunRecord, load_curves, load_runs, q_values
from cvrp_lab.analysis.stats import (
    AggregateComparison,
    InstanceComparison,
    aggregate,
    compare_on_instance,
    holm_adjust,
)
from cvrp_lab.analysis.tables import aggregate_table, comparison_table, medians_table
from cvrp_lab.registry import PROTOTYPE_BLACK_BOX, PROTOTYPE_GRAY_BOX, spec_by_name

BLACK_BOX_ALGORITHMS = (
    "comma-ea",
    "annealing",
    "adaptive-ea",
    "fixed-theta-1",
    "fixed-theta-best",
    "eda-edge",
    "eda-node",
    "map-elites",
    "lahc",
)
GRAY_BOX_ALGORITHMS = ("guided-graybox",)
CONVERGENCE_ALGORITHMS = (
    PROTOTYPE_BLACK_BOX,
    "annealing",
    "adaptive-ea",
    "eda-edge",
    "map-elites",
    "lahc",
    PROTOTYPE_GRAY_BOX,
    "guided-graybox",
)
BOXPLOT_BLACK_BOX = (PROTOTYPE_BLACK_BOX, "annealing", "adaptive-ea", "lahc")
BOXPLOT_GRAY_BOX = (PROTOTYPE_GRAY_BOX, "greedy-nearest-neighbor", "guided-graybox")
QD_FIGURE_INSTANCES = ("X-n162-k11", "X-n298-k31", "X-n766-k71")
THETA_INSTANCE = "X-n298-k31"
CONVERGENCE_INSTANCES = ("X-n162-k11", "X-n766-k71")


def instance_order(names: set[str]) -> list[str]:
    """Экземпляры по возрастанию размера."""
    return sorted(names, key=lambda name: int(name.split("-")[1][1:]))


def load_bks(configs_dir: Path) -> dict[str, float]:
    """Лучшие известные значения тестовых экземпляров."""
    payload = json.loads((configs_dir / "bks.json").read_text(encoding="utf-8"))
    return {name: float(value) for name, value in payload["values"].items()}


def compare_against(
    records: list[RunRecord],
    algorithm: str,
    baseline: str,
    instances: list[str],
) -> list[InstanceComparison]:
    """Сравнить алгоритм с прототипом на всех экземплярах с поправкой Холма."""
    comparisons = [
        compare_on_instance(
            instance,
            q_values(records, algorithm, instance),
            q_values(records, baseline, instance),
        )
        for instance in instances
    ]
    return holm_adjust(comparisons)


def write_processed_summary(
    records: list[RunRecord], instances: list[str], processed_dir: Path
) -> None:
    """Сводный CSV: медиана и размах Q_B каждого алгоритма на экземпляре."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    algorithms = sorted({record.algorithm for record in records})
    with (processed_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["algorithm", "instance", "runs", "median_q_b", "min_q_b", "max_q_b"])
        for algorithm in algorithms:
            for instance in instances:
                values = q_values(records, algorithm, instance)
                if not values:
                    continue
                writer.writerow(
                    [
                        algorithm,
                        instance,
                        len(values),
                        median(values),
                        min(values),
                        max(values),
                    ]
                )


def build_assets(repo_root: Path) -> dict[str, Any]:
    """Построить все таблицы и рисунки; вернуть сводку для журнала."""
    results_dir = repo_root / "results" / "raw"
    configs_dir = repo_root / "configs"
    tables_dir = repo_root / "report" / "tables"
    figures_dir = repo_root / "report" / "figures"
    processed_dir = repo_root / "results" / "processed"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    records = load_runs(results_dir / "runs.csv")
    instances = instance_order({record.instance for record in records})
    bks = load_bks(configs_dir)
    budgets = {record.instance: 100 * record.n for record in records}
    titles = {name: short_title(name) for name in {record.algorithm for record in records}}

    write_processed_summary(records, instances, processed_dir)

    first_group = [PROTOTYPE_BLACK_BOX, "comma-ea", "annealing", "adaptive-ea", "lahc"]
    second_group = [
        PROTOTYPE_BLACK_BOX,
        "fixed-theta-1",
        "fixed-theta-best",
        "eda-edge",
        "eda-node",
        "map-elites",
    ]
    third_group = [
        "greedy-nearest-neighbor",
        PROTOTYPE_GRAY_BOX,
        "guided-graybox",
    ]
    grouped = runs_to_values(records, list({*first_group, *second_group, *third_group}))
    (tables_dir / "medians_main.tex").write_text(
        medians_table(
            {name: grouped[name] for name in first_group},
            titles,
            instances,
            bks,
            caption="Медианы $Q_B$ на тестовых экземплярах: прототип black-box, "
            "алгоритмы разделов 3.1 и 3.5",
            label="tab:medians-main",
        ),
        encoding="utf-8",
    )
    (tables_dir / "medians_second.tex").write_text(
        medians_table(
            {name: grouped[name] for name in second_group},
            titles,
            instances,
            bks,
            caption="Медианы $Q_B$: адаптация шага (3.2), EDA (3.3) и MAP-Elites (3.4)",
            label="tab:medians-second",
        ),
        encoding="utf-8",
    )
    (tables_dir / "medians_gray.tex").write_text(
        medians_table(
            {name: grouped[name] for name in third_group},
            titles,
            instances,
            bks,
            caption="Медианы $Q_B$ в режиме gray-box",
            label="tab:medians-gray",
        ),
        encoding="utf-8",
    )

    summary_rows: list[tuple[str, str, AggregateComparison]] = []
    details: dict[str, list[InstanceComparison]] = {}
    for algorithm in [*BLACK_BOX_ALGORITHMS, *GRAY_BOX_ALGORITHMS]:
        for baseline, base_key in (
            (PROTOTYPE_BLACK_BOX, "bb"),
            (PROTOTYPE_GRAY_BOX, "gb"),
        ):
            comparisons = compare_against(records, algorithm, baseline, instances)
            details[f"{algorithm}-vs-{base_key}"] = comparisons
            summary_rows.append((titles[algorithm], titles[baseline], aggregate(comparisons)))
    (tables_dir / "aggregate.tex").write_text(
        aggregate_table(
            summary_rows,
            caption="Сводное сравнение с прототипами по всем тестовым экземплярам: "
            "односторонний критерий Уилкоксона по медианам на экземплярах, медиана "
            "относительного улучшения, число экземпляров со значимым отличием "
            "(Манн--Уитни, поправка Холма, $\\alpha=0{,}05$) и среднее $A_{12}$",
            label="tab:aggregate",
        ),
        encoding="utf-8",
    )
    (tables_dir / "lahc_vs_bb.tex").write_text(
        comparison_table(
            details["lahc-vs-bb"],
            caption="Раздел 3.5: LAHC против OnePlusOneEA на тестовых экземплярах",
            label="tab:lahc-vs-bb",
        ),
        encoding="utf-8",
    )
    (tables_dir / "graybox_vs_gb.tex").write_text(
        comparison_table(
            details["guided-graybox-vs-gb"],
            caption="Раздел 3.6: направленный gray-box поиск против GreedyInitializedEA",
            label="tab:graybox-vs-gb",
        ),
        encoding="utf-8",
    )

    curves = {name: load_curves(results_dir / "curves", name) for name in CONVERGENCE_ALGORITHMS}
    for instance in CONVERGENCE_INSTANCES:
        convergence_figure(
            curves,
            titles,
            instance,
            budgets[instance],
            figures_dir / f"convergence_{instance}.pdf",
        )
    grouped_boxplot(
        {name: grouped[name] for name in BOXPLOT_BLACK_BOX},
        titles,
        bks,
        figures_dir / "boxplot_blackbox.pdf",
    )
    grouped_boxplot(
        {name: grouped[name] for name in BOXPLOT_GRAY_BOX},
        titles,
        bks,
        figures_dir / "boxplot_graybox.pdf",
    )
    theta_dynamics_figure(
        load_curves(results_dir / "curves", "adaptive-ea"),
        load_curves(results_dir / "curves", "fixed-theta-1"),
        load_curves(results_dir / "curves", "fixed-theta-best"),
        THETA_INSTANCE,
        budgets[THETA_INSTANCE],
        figures_dir / "theta_dynamics.pdf",
    )
    map_curves = load_curves(results_dir / "curves", "map-elites")
    map_by_instance: dict[str, list[CurveRecord]] = {
        instance: [record for record in map_curves if record.instance == instance]
        for instance in QD_FIGURE_INSTANCES
    }
    qd_archive_figure(map_by_instance, bks, figures_dir / "qd_archive.pdf")
    qd_fill_figure(map_by_instance, budgets, figures_dir / "qd_fill.pdf")

    aggregates_json = {
        key: {
            "wilcoxon_p": aggregate(value).wilcoxon_p,
            "median_improvement_percent": aggregate(value).median_improvement_percent,
            "significant_instances": aggregate(value).significant_instances,
            "mean_a12": aggregate(value).mean_a12,
        }
        for key, value in details.items()
    }
    (processed_dir / "aggregates.json").write_text(
        json.dumps(aggregates_json, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return aggregates_json


def short_title(name: str) -> str:
    """Короткая подпись алгоритма для таблиц и легенд."""
    titles = {
        PROTOTYPE_BLACK_BOX: "OnePlusOneEA",
        PROTOTYPE_GRAY_BOX: "GreedyInitEA",
        "greedy-nearest-neighbor": "Жадная",
        "comma-ea": "(мю,лямбда)-ЭА",
        "annealing": "Отжиг",
        "adaptive-ea": "Адаптивный",
        "fixed-theta-1": "Фикс. тета=1",
        "fixed-theta-best": "Фикс. тета*",
        "eda-edge": "EDA-рёбра",
        "eda-node": "EDA-позиции",
        "map-elites": "MAP-Elites",
        "lahc": "LAHC",
        "guided-graybox": "Gray-box поиск",
    }
    if name in titles:
        return titles[name]
    return spec_by_name(name).title
