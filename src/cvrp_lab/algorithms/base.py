"""Базовые классы алгоритмов поиска и их привязка к пакету курса.

Алгоритм реализует метод :meth:`SearchAlgorithm.search` и работает только с
представлением доступа своего режима; режим задан классом алгоритма, поэтому
подменить его при запуске нельзя. Класс :class:`ViewOptimizer` соединяет
алгоритм с интерфейсом ``Optimizer`` пакета курса: строит представление
нужного режима поверх бюджетированной цели и запускает поиск.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, ClassVar

from cvrp_lab.access import (
    BlackBoxView,
    GrayBoxView,
    QDView,
    make_black_box_view,
    make_gray_box_view,
    make_qd_view,
)
from cvrp_lab.course import BudgetedObjective, OptimizationResult, Optimizer

if TYPE_CHECKING:
    from cvrp_lab.course import ProblemInstance


class AccessMode(Enum):
    """Режим доступа алгоритма к данным задачи."""

    BLACK_BOX = "black-box"
    QD = "qd"
    GRAY_BOX = "gray-box"


class SearchAlgorithm[ViewT: BlackBoxView](ABC):
    """Алгоритм поиска по перестановкам в заданном режиме доступа."""

    mode: ClassVar[AccessMode]

    @abstractmethod
    def search(self, view: ViewT, rng: random.Random) -> None:
        """Искать до исчерпания бюджета, оценивая решения через view."""


class BlackBoxAlgorithm(SearchAlgorithm[BlackBoxView], ABC):
    """Алгоритм режима black-box."""

    mode: ClassVar[AccessMode] = AccessMode.BLACK_BOX


class QDAlgorithm(SearchAlgorithm[QDView], ABC):
    """Алгоритм режима QD."""

    mode: ClassVar[AccessMode] = AccessMode.QD


class GrayBoxAlgorithm(SearchAlgorithm[GrayBoxView], ABC):
    """Алгоритм режима gray-box."""

    mode: ClassVar[AccessMode] = AccessMode.GRAY_BOX


AnyAlgorithm = BlackBoxAlgorithm | QDAlgorithm | GrayBoxAlgorithm


class ViewOptimizer(Optimizer):
    """Запуск алгоритма поиска через представление его режима доступа."""

    def __init__(
        self,
        instance: ProblemInstance,
        algorithm: AnyAlgorithm,
        budget: int | None = None,
        seed: int | None = None,
        backend: str = "cpp",
    ) -> None:
        """Сохранить алгоритм; бюджет и генератор задаёт базовый класс курса."""
        super().__init__(instance, budget=budget, seed=seed, backend=backend)  # pyright: ignore[reportUnknownMemberType]
        self.algorithm = algorithm

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        """Построить представление режима алгоритма и передать ему управление."""
        if isinstance(self.algorithm, QDAlgorithm):
            self.algorithm.search(make_qd_view(objective), rng)
        elif isinstance(self.algorithm, GrayBoxAlgorithm):
            self.algorithm.search(make_gray_box_view(objective), rng)
        else:
            self.algorithm.search(make_black_box_view(objective), rng)


def run_algorithm(
    instance: ProblemInstance,
    algorithm: AnyAlgorithm,
    budget: int | None = None,
    seed: int | None = None,
    backend: str = "cpp",
) -> OptimizationResult:
    """Выполнить один запуск алгоритма и вернуть результат пакета курса."""
    optimizer = ViewOptimizer(instance, algorithm, budget=budget, seed=seed, backend=backend)
    return optimizer.solve()
