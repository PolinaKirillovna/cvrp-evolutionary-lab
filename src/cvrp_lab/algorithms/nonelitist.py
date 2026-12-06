"""Раздел 3.1: неэлитический (μ, λ)-эволюционный алгоритм.

Алгоритм держит μ родителей и в каждом поколении порождает λ потомков,
выбирая родителя равномерно. Отбор «запятая»: новыми родителями становятся
λ лучших потомков, усечённые до μ; родители в отбор не входят, поэтому
алгоритм неэлитический. Лучшее решение за запуск сохраняет учёт бюджета
пакета курса, так что потеря текущего лучшего не портит метрику Q_B.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from cvrp_lab.access import BlackBoxView
from cvrp_lab.algorithms.base import BlackBoxAlgorithm
from cvrp_lab.course import BudgetExhausted
from cvrp_lab.operators import (
    Insertion,
    Inversion,
    MutationOperator,
    OperatorMix,
    OrOpt,
)

DEFAULT_MU = 2
DEFAULT_LAMBDA = 10


def default_operator_mix() -> MutationOperator:
    """Смесь операторов по умолчанию: инверсия, вставка и or-opt."""
    return OperatorMix(
        operators=(Inversion(), Insertion(), OrOpt()),
        weights=(1.0, 1.0, 1.0),
    )


@dataclass(frozen=True)
class CommaSelectionConfig:
    """Параметры (μ, λ)-ЭА.

    Attributes:
        mu: Число родителей.
        lambda_size: Число потомков в поколении; не меньше μ.
        operator: Оператор мутации.
    """

    mu: int = DEFAULT_MU
    lambda_size: int = DEFAULT_LAMBDA
    operator: MutationOperator = field(default_factory=default_operator_mix)

    def __post_init__(self) -> None:
        """Проверить согласованность размеров популяции."""
        if self.mu < 1 or self.lambda_size < self.mu:
            raise ValueError("Требуется 1 <= mu <= lambda_size")


class CommaSelectionEA(BlackBoxAlgorithm):
    """Неэлитический (μ, λ)-ЭА со смесью операторов мутации."""

    def __init__(self, config: CommaSelectionConfig | None = None) -> None:
        """Создать алгоритм с конфигурацией по умолчанию или заданной."""
        self.config = config if config is not None else CommaSelectionConfig()

    def search(self, view: BlackBoxView, rng: random.Random) -> None:
        """Запустить (μ, λ)-поиск до исчерпания бюджета."""
        config = self.config
        parents: list[tuple[float, list[int]]] = []
        for unused_index in range(config.mu):
            permutation = list(range(view.n))
            rng.shuffle(permutation)
            parents.append((view.evaluate(permutation), permutation))

        try:
            while True:
                offspring: list[tuple[float, list[int]]] = []
                for unused_index in range(config.lambda_size):
                    unused_cost, parent = parents[rng.randrange(len(parents))]
                    child = config.operator.apply(parent, rng)
                    offspring.append((view.evaluate(child), child))
                offspring.sort(key=lambda pair: pair[0])
                parents = offspring[: config.mu]
        except BudgetExhausted:
            return
