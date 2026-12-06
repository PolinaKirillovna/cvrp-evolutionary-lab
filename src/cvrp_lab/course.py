# pyright: basic
"""Типизированный доступ к пакету курса CVRP.

Все импорты из пакета курса собраны в одном модуле, чтобы остальной код
зависел только от явно перечисленных имён. Сам пакет курса расположен в
``vendor/cvrp-course`` и используется без изменений, поэтому только для
этого модуля режим pyright ослаблен до basic: строгая проверка требовала бы
полных аннотаций в чужом коде.
"""

from __future__ import annotations

from CVRP import (
    BudgetedObjective,
    BudgetExhausted,
    GreedyInitializedEA,
    GreedyNearestNeighbor,
    OnePlusOneEA,
    OptimizationResult,
    Optimizer,
    ProblemInstance,
    available_instances,
    load_instance,
    nearest_neighbor_permutation,
)


def load_named_instance(name: str) -> ProblemInstance:
    """Загрузить экземпляр по имени с точным типом результата.

    Параметр ``name_or_path`` в пакете курса не аннотирован, поэтому
    строгая проверка типов видит результат как частично неизвестный.
    """
    return load_instance(name)


def history_values(result: OptimizationResult) -> list[float]:
    """История оценок запуска списком чисел с точным типом."""
    return [float(value) for value in result.history]


def instance_of(objective: BudgetedObjective) -> ProblemInstance:
    """Вернуть экземпляр задачи бюджетированной цели с точным типом.

    Атрибут ``instance`` в пакете курса не аннотирован, поэтому строгая
    проверка типов видит его как Unknown; этот аксессор восстанавливает тип.
    """
    return objective.instance


__all__ = [
    "BudgetExhausted",
    "BudgetedObjective",
    "GreedyInitializedEA",
    "GreedyNearestNeighbor",
    "OnePlusOneEA",
    "OptimizationResult",
    "Optimizer",
    "ProblemInstance",
    "available_instances",
    "history_values",
    "instance_of",
    "load_instance",
    "load_named_instance",
    "nearest_neighbor_permutation",
]
