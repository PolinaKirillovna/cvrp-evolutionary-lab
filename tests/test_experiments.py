"""Тесты инфраструктуры экспериментов: прореживание кривых и выбор экземпляров."""

from __future__ import annotations

from cvrp_lab.analysis.loading import curve_on_grid
from cvrp_lab.experiments.instance_selection import customers_in, select_instances
from cvrp_lab.experiments.runner import thin_curve


def test_thin_curve_keeps_minima_and_order() -> None:
    """Прореженная кривая сохраняет каждое улучшение и конец истории."""
    history = [10.0, 9.0, 9.5, 8.0, 8.0, 8.0, 7.0, 7.0, 7.5, 7.2]
    curve = thin_curve(history, points=5)
    evaluations = [point[0] for point in curve]
    values = [point[1] for point in curve]
    assert evaluations == sorted(evaluations)
    assert values == sorted(values, reverse=True)
    assert (2, 9.0) in curve
    assert (4, 8.0) in curve
    assert (7, 7.0) in curve
    assert curve[-1][0] == len(history)


def test_curve_on_grid_interpolates_stepwise() -> None:
    """Восстановление кривой на сетке кусочно-постоянно."""
    curve = [(1, 10.0), (5, 8.0), (20, 6.0)]
    values = curve_on_grid(curve, [1, 3, 5, 10, 20, 30])
    assert values == [10.0, 10.0, 8.0, 8.0, 6.0, 6.0]


def test_instance_selection_is_deterministic_and_disjoint() -> None:
    """Выбор экземпляров детерминирован и не пересекается между группами."""
    first = select_instances()
    second = select_instances()
    assert first.test == second.test
    assert first.training == second.training
    assert not set(first.test) & set(first.training)
    assert len(first.test) == 10
    assert len(first.training) == 10
    # По два тестовых из каждой пятой части отсортированных по размеру имён.
    sizes = sorted(customers_in(name) for name in first.test)
    assert sizes[0] < 200 and sizes[-1] > 700
