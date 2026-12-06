# pyright: basic
"""Рисунки отчёта: сходимость, диаграммы размаха, динамика θ и архива QD.

Все подписи на русском. Линии различаются не только цветом, но и стилем,
чтобы рисунки читались при печати в оттенках серого. Для этого модуля
режим pyright ослаблен до basic: заглушки matplotlib не покрывают все
используемые перегрузки, а добавлять точечные подавления к каждому вызову
построения графика бессмысленно.
"""

from __future__ import annotations

from pathlib import Path
from statistics import median
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from cvrp_lab.analysis.loading import CurveRecord, RunRecord, curve_on_grid

FloatArray = NDArray[np.float64]

GRID_POINTS = 200
STYLE_CYCLE: tuple[dict[str, Any], ...] = (
    {"color": "#000000", "linestyle": "-"},
    {"color": "#d95f02", "linestyle": "--"},
    {"color": "#7570b3", "linestyle": "-."},
    {"color": "#1b9e77", "linestyle": ":"},
    {"color": "#e7298a", "linestyle": "-"},
    {"color": "#666666", "linestyle": "--"},
    {"color": "#a6611a", "linestyle": "-."},
    {"color": "#018571", "linestyle": ":"},
)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def quartile_band(matrix: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Медиана и квартили по запускам (ось 0 — запуски)."""
    lower: FloatArray = np.quantile(matrix, 0.25, axis=0)
    middle: FloatArray = np.quantile(matrix, 0.5, axis=0)
    upper: FloatArray = np.quantile(matrix, 0.75, axis=0)
    return lower, middle, upper


def convergence_figure(
    curves_by_algorithm: dict[str, list[CurveRecord]],
    titles: dict[str, str],
    instance: str,
    budget: int,
    out_path: Path,
) -> None:
    """Кривые лучшего значения: медиана и межквартильный размах."""
    grid = [max(1, round(step)) for step in np.linspace(1, budget, GRID_POINTS)]
    figure, axes = plt.subplots(figsize=(5.4, 3.2))
    for index, (algorithm, records) in enumerate(curves_by_algorithm.items()):
        rows = [record for record in records if record.instance == instance]
        if not rows:
            continue
        matrix = np.array([curve_on_grid(record.curve, grid) for record in rows])
        lower, middle, upper = quartile_band(matrix)
        style = STYLE_CYCLE[index % len(STYLE_CYCLE)]
        axes.plot(grid, middle, label=titles.get(algorithm, algorithm), linewidth=1.2, **style)
        axes.fill_between(grid, lower, upper, alpha=0.15, color=style["color"], linewidth=0)
    axes.set_xlabel("Число вычислений функции приспособленности")
    axes.set_ylabel("Лучшая стоимость")
    axes.set_xlim(0, budget)
    axes.grid(alpha=0.25)
    axes.legend(ncols=2)
    figure.savefig(out_path)
    plt.close(figure)


def grouped_boxplot(
    values: dict[str, dict[str, list[float]]],
    titles: dict[str, str],
    bks: dict[str, float],
    out_path: Path,
) -> None:
    """Диаграммы размаха Q_B/BKS по экземплярам для нескольких алгоритмов.

    Args:
        values: алгоритм -> экземпляр -> список Q_B.
        titles: подписи алгоритмов.
        bks: лучшие известные значения по экземплярам.
        out_path: путь к файлу рисунка.
    """
    algorithms = list(values)
    instances = sorted(
        {instance for per_algorithm in values.values() for instance in per_algorithm},
        key=lambda name: int(name.split("-")[1][1:]),
    )
    figure, axes = plt.subplots(figsize=(6.0, 3.4))
    group_width = 0.8
    box_width = group_width / max(1, len(algorithms))
    for algorithm_index, algorithm in enumerate(algorithms):
        data = [
            [value / bks[instance] for value in values[algorithm].get(instance, [])]
            for instance in instances
        ]
        positions = [
            instance_index + (algorithm_index - (len(algorithms) - 1) / 2) * box_width
            for instance_index in range(len(instances))
        ]
        style = STYLE_CYCLE[algorithm_index % len(STYLE_CYCLE)]
        parts = axes.boxplot(
            data,
            positions=positions,
            widths=box_width * 0.85,
            showfliers=False,
            patch_artist=True,
            medianprops={"color": style["color"], "linewidth": 2.2},
            whiskerprops={"color": style["color"]},
            capprops={"color": style["color"], "linewidth": 1.6},
        )
        for patch in parts["boxes"]:
            patch.set_facecolor(style["color"])
            patch.set_edgecolor(style["color"])
            patch.set_alpha(0.45)
        axes.plot([], [], color=style["color"], label=titles.get(algorithm, algorithm))
    axes.set_xticks(range(len(instances)))
    axes.set_xticklabels([name.replace("X-", "") for name in instances], rotation=30, ha="right")
    axes.set_ylabel("Q_B / BKS")
    axes.grid(alpha=0.25, axis="y")
    axes.legend(ncols=2)
    figure.savefig(out_path)
    plt.close(figure)


def theta_dynamics_figure(
    adaptive_curves: list[CurveRecord],
    fixed_one_curves: list[CurveRecord],
    fixed_best_curves: list[CurveRecord],
    instance: str,
    budget: int,
    out_path: Path,
) -> None:
    """Динамика приспособленности (вверху) и θ (внизу) на одном экземпляре."""
    grid = [max(1, round(step)) for step in np.linspace(1, budget, GRID_POINTS)]
    figure, (axes_cost, axes_theta) = plt.subplots(
        2, 1, figsize=(5.4, 4.4), sharex=True, height_ratios=(2, 1)
    )
    labeled = (
        ("Адаптивный ЭА", adaptive_curves, STYLE_CYCLE[0]),
        ("Фиксированный шаг, тета = 1", fixed_one_curves, STYLE_CYCLE[1]),
        ("Лучший фиксированный шаг", fixed_best_curves, STYLE_CYCLE[2]),
    )
    for label, records, style in labeled:
        rows = [record for record in records if record.instance == instance]
        if not rows:
            continue
        matrix = np.array([curve_on_grid(record.curve, grid) for record in rows])
        lower, middle, upper = quartile_band(matrix)
        axes_cost.plot(grid, middle, label=label, linewidth=1.2, **style)
        axes_cost.fill_between(grid, lower, upper, alpha=0.15, color=style["color"], linewidth=0)
    theta_rows = [record for record in adaptive_curves if record.instance == instance]
    theta_matrix_rows: list[list[float]] = []
    for record in theta_rows:
        trace = [(int(point[0]), float(point[1])) for point in record.extras["theta_trace"]]
        theta_matrix_rows.append(curve_on_grid_theta(trace, grid))
    theta_matrix = np.array(theta_matrix_rows)
    lower, middle, upper = quartile_band(theta_matrix)
    axes_theta.plot(grid, middle, linewidth=1.2, **STYLE_CYCLE[0])
    axes_theta.fill_between(
        grid, lower, upper, alpha=0.15, color=STYLE_CYCLE[0]["color"], linewidth=0
    )
    axes_cost.set_ylabel("Лучшая стоимость")
    axes_cost.grid(alpha=0.25)
    axes_cost.legend()
    axes_theta.set_xlabel("Число вычислений функции приспособленности")
    axes_theta.set_ylabel("θ")
    axes_theta.grid(alpha=0.25)
    axes_theta.set_xlim(0, budget)
    figure.savefig(out_path)
    plt.close(figure)


def curve_on_grid_theta(trace: list[tuple[int, float]], grid: list[int]) -> list[float]:
    """Значение θ на сетке: кусочно-постоянная интерполяция следа."""
    values: list[float] = []
    position = 0
    current = trace[0][1] if trace else 0.0
    for point in grid:
        while position < len(trace) and trace[position][0] <= point:
            current = trace[position][1]
            position += 1
        values.append(current)
    return values


def qd_archive_figure(
    map_elites_curves: dict[str, list[CurveRecord]],
    bks: dict[str, float],
    out_path: Path,
) -> None:
    """Лучшие стоимости по ячейкам архива для нескольких экземпляров."""
    instances = list(map_elites_curves)
    figure, axes_list = plt.subplots(
        1, len(instances), figsize=(2.1 * len(instances) + 1.2, 2.6), sharey=False
    )
    axes_array = [axes_list] if len(instances) == 1 else list(axes_list)
    for axes, instance in zip(axes_array, instances, strict=True):
        records = map_elites_curves[instance]
        per_cell: dict[int, list[float]] = {}
        for record in records:
            archive: dict[str, float] = record.extras["archive"]
            for cell, cost in archive.items():
                per_cell.setdefault(int(cell), []).append(float(cost))
        cells = sorted(per_cell)
        medians = [median(per_cell[cell]) / bks[instance] for cell in cells]
        frequencies = [len(per_cell[cell]) / len(records) for cell in cells]
        bars = axes.bar(cells, medians, color="#7570b3", alpha=0.8)
        for bar, frequency in zip(bars, frequencies, strict=True):
            bar.set_alpha(0.25 + 0.75 * frequency)
        axes.set_title(instance.replace("X-", ""), fontsize=8)
        axes.set_xlabel("Число выездов")
        axes.grid(alpha=0.25, axis="y")
    axes_array[0].set_ylabel("Медиана стоимости / BKS")
    figure.savefig(out_path)
    plt.close(figure)


def qd_fill_figure(
    map_elites_curves: dict[str, list[CurveRecord]],
    budgets: dict[str, int],
    out_path: Path,
) -> None:
    """Динамика заполнения архива: число ячеек от доли бюджета."""
    figure, axes = plt.subplots(figsize=(5.4, 3.0))
    for index, (instance, records) in enumerate(map_elites_curves.items()):
        budget = budgets[instance]
        grid = [max(1, round(step)) for step in np.linspace(1, budget, GRID_POINTS)]
        matrix_rows: list[list[float]] = []
        for record in records:
            trace = [(int(point[0]), float(point[1])) for point in record.extras["archive_trace"]]
            matrix_rows.append(curve_on_grid_theta(trace, grid))
        matrix = np.array(matrix_rows)
        lower, middle, upper = quartile_band(matrix)
        fraction = np.array(grid) / budget
        style = STYLE_CYCLE[index % len(STYLE_CYCLE)]
        axes.plot(fraction, middle, label=instance.replace("X-", ""), linewidth=1.2, **style)
        axes.fill_between(fraction, lower, upper, alpha=0.15, color=style["color"], linewidth=0)
    axes.set_xlabel("Доля израсходованного бюджета")
    axes.set_ylabel("Заполненные ячейки архива")
    axes.grid(alpha=0.25)
    axes.legend()
    figure.savefig(out_path)
    plt.close(figure)


def runs_to_values(
    records: list[RunRecord], algorithms: list[str]
) -> dict[str, dict[str, list[float]]]:
    """Сгруппировать Q_B: алгоритм -> экземпляр -> значения."""
    grouped: dict[str, dict[str, list[float]]] = {algorithm: {} for algorithm in algorithms}
    for record in records:
        if record.algorithm in grouped:
            grouped[record.algorithm].setdefault(record.instance, []).append(record.q_b)
    return grouped
