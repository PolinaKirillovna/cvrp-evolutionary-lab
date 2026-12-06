"""Раздел 3.4: MAP-Elites с признаком «число выездов из депо».

Архив хранит для каждого встреченного числа маршрутов лучшую перестановку.
Число маршрутов определяется оптимальным разбиением уже оценённой
перестановки и доступно через представление QD без расхода бюджета.
Родитель выбирается равномерно из заполненных ячеек, потомок получается
смесью операторов мутации; ячейка обновляется, если потомок строго лучше
её текущего элитного решения или ячейка пуста.

След поиска (занятость архива и лучшие стоимости по ячейкам) сохраняется
для рисунков отчёта.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from cvrp_lab.access import QDView
from cvrp_lab.algorithms.base import QDAlgorithm
from cvrp_lab.course import BudgetExhausted
from cvrp_lab.operators import (
    Insertion,
    Inversion,
    MutationOperator,
    OperatorMix,
    OrOpt,
)

DEFAULT_INITIAL_SOLUTIONS = 10
DEFAULT_TRACE_POINTS = 200
MINIMUM_TRACE_POINTS = 2
DEFAULT_GATE_EXPLORATION = 0.15


def default_qd_operator() -> MutationOperator:
    """Смесь операторов по умолчанию для MAP-Elites."""
    return OperatorMix(
        operators=(Inversion(), Insertion(), OrOpt()),
        weights=(1.0, 1.0, 1.0),
    )


@dataclass(frozen=True)
class MapElitesConfig:
    """Параметры MAP-Elites.

    Attributes:
        initial_solutions: Число случайных решений для заполнения архива.
        operator: Оператор мутации.
        trace_points: Сколько точек следа заполненности сохранять.
        gate_exploration: Вероятность вычислить признак заведомо
            бесперспективного потомка. Признак — это вызов
            ``instance.routes`` с квадратичной стоимостью, поэтому он
            вычисляется только для потомков, способных улучшить архив,
            а для остальных — изредка, чтобы архив мог открывать новые
            ячейки с плохой стоимостью.
    """

    initial_solutions: int = DEFAULT_INITIAL_SOLUTIONS
    operator: MutationOperator = field(default_factory=default_qd_operator)
    trace_points: int = DEFAULT_TRACE_POINTS
    gate_exploration: float = DEFAULT_GATE_EXPLORATION

    def __post_init__(self) -> None:
        """Проверить области допустимых значений параметров."""
        if self.initial_solutions < 1:
            raise ValueError("initial_solutions должен быть положительным")
        if self.trace_points < MINIMUM_TRACE_POINTS:
            raise ValueError("trace_points должен быть не меньше двух")
        if not 0 <= self.gate_exploration <= 1:
            raise ValueError("gate_exploration должен лежать в [0, 1]")


@dataclass(frozen=True)
class ArchiveSnapshot:
    """Точка следа поиска: занятость архива после данного числа оценок."""

    evaluations: int
    filled_cells: int
    best_cost: float


class MapElites(QDAlgorithm):
    """MAP-Elites по числу выездов из депо.

    Attributes:
        archive: Ячейка «число маршрутов» -> (стоимость, перестановка).
        trace: Снимки занятости архива по ходу поиска.
    """

    def __init__(self, config: MapElitesConfig | None = None) -> None:
        """Создать алгоритм с пустым архивом."""
        self.config = config if config is not None else MapElitesConfig()
        self.archive: dict[int, tuple[float, list[int]]] = {}
        self.trace: list[ArchiveSnapshot] = []

    def record(self, evaluations: int) -> None:
        """Сохранить снимок архива, прореживая след до trace_points точек."""
        best = min(cost for cost, unused_perm in self.archive.values())
        self.trace.append(
            ArchiveSnapshot(
                evaluations=evaluations,
                filled_cells=len(self.archive),
                best_cost=best,
            )
        )

    def gate_allows(self, parent_cell: int, child_cost: float) -> bool:
        """Может ли потомок обновить архив: он лучше элиты своей родительской ячейки.

        Признак потомка — дорогой вызов ``routes`` с квадратичной
        стоимостью, поэтому он вычисляется для потомков, улучшивших элиту
        родительской ячейки (именно такие обновления двигают Q_B), а для
        остальных — с вероятностью gate_exploration, чтобы архив продолжал
        открывать и улучшать соседние ячейки.
        """
        incumbent = self.archive.get(parent_cell)
        return incumbent is None or child_cost < incumbent[0]

    def offer(self, view: QDView, permutation: list[int], cost: float) -> None:
        """Поместить решение в ячейку его числа маршрутов, если оно лучше."""
        cell = view.route_count(permutation)
        incumbent = self.archive.get(cell)
        if incumbent is None or cost < incumbent[0]:
            self.archive[cell] = (cost, permutation)

    def search(self, view: QDView, rng: random.Random) -> None:
        """Заполнить архив случайными решениями и улучшать его мутациями."""
        config = self.config
        self.archive = {}
        self.trace = []
        trace_step = max(1, view.budget // config.trace_points)
        evaluations = 0
        try:
            for unused_index in range(config.initial_solutions):
                permutation = list(range(view.n))
                rng.shuffle(permutation)
                cost = view.evaluate(permutation)
                evaluations += 1
                self.offer(view, permutation, cost)
                if evaluations % trace_step == 0:
                    self.record(evaluations)
            while True:
                cells = list(self.archive)
                parent_cell = cells[rng.randrange(len(cells))]
                unused_cost, parent = self.archive[parent_cell]
                child = config.operator.apply(parent, rng)
                child_cost = view.evaluate(child)
                evaluations += 1
                if self.gate_allows(parent_cell, child_cost) or (
                    rng.random() < config.gate_exploration
                ):
                    self.offer(view, child, child_cost)
                if evaluations % trace_step == 0:
                    self.record(evaluations)
        except BudgetExhausted:
            if self.archive:
                self.record(evaluations)
