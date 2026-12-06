"""Представления доступа к задаче: black-box, QD и gray-box.

Алгоритм получает не ``ProblemInstance``, а неизменяемое представление,
в котором есть только разрешённые для его режима поля и методы. Доступ к
запрещённым данным невозможен по построению: представление не хранит ссылку
на экземпляр задачи, а разрешённые операции захватывают её через замыкание.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cvrp_lab.course import BudgetedObjective, instance_of

Permutation = Sequence[int]


class NotEvaluatedError(RuntimeError):
    """Запрошено разбиение перестановки, которая ещё не оценена."""


@dataclass(frozen=True)
class BlackBoxView:
    """Режим black-box: число клиентов, бюджет и оценка перестановок.

    Attributes:
        n: Число клиентов в экземпляре.
        budget: Полный бюджет вычислений функции приспособленности.
        evaluate: Оценка перестановки; расходует единицу бюджета.
        remaining: Оставшийся бюджет вычислений.
    """

    n: int
    budget: int
    evaluate: Callable[[Permutation], float]
    remaining: Callable[[], int]


@dataclass(frozen=True)
class QDView(BlackBoxView):
    """Режим QD: black-box и число маршрутов уже оценённой перестановки.

    Attributes:
        route_count: Число маршрутов в оптимальном разбиении перестановки,
            уже оценённой в этом запуске; бюджет не расходуется.
    """

    route_count: Callable[[Permutation], int]


@dataclass(frozen=True)
class GrayBoxView(BlackBoxView):
    """Режим gray-box: black-box и данные экземпляра задачи.

    Attributes:
        capacity: Грузоподъёмность автомобиля.
        node_q: Запросы клиентов.
        dist: Матрица попарных расстояний между клиентами.
        depot_dist: Расстояния от депо до клиентов.
        routes: Маршруты оптимального разбиения уже оценённой перестановки;
            бюджет не расходуется.
    """

    capacity: float
    node_q: tuple[float, ...]
    dist: tuple[tuple[float, ...], ...]
    depot_dist: tuple[float, ...]
    routes: Callable[[Permutation], list[list[int]]]


@dataclass(frozen=True)
class TrackedEvaluate:
    """Оценка перестановок с учётом того, какие уже были оценены.

    Attributes:
        evaluate: Оценка перестановки с запоминанием её ключа.
        require_evaluated: Проверка «перестановка уже оценена»; иначе
            возбуждается :class:`NotEvaluatedError`.
    """

    evaluate: Callable[[Permutation], float]
    require_evaluated: Callable[[Permutation], None]


def tracked_evaluate(objective: BudgetedObjective) -> TrackedEvaluate:
    """Обернуть оценку цели учётом уже оценённых перестановок."""
    seen: set[tuple[int, ...]] = set()

    def evaluate(permutation: Permutation) -> float:
        value = objective.evaluate(permutation)
        seen.add(tuple(int(node) for node in permutation))
        return value

    def require_evaluated(permutation: Permutation) -> None:
        if tuple(int(node) for node in permutation) not in seen:
            raise NotEvaluatedError(
                "Перестановка не была оценена в этом запуске; сначала вызовите evaluate"
            )

    return TrackedEvaluate(evaluate=evaluate, require_evaluated=require_evaluated)


def make_black_box_view(objective: BudgetedObjective) -> BlackBoxView:
    """Построить представление black-box поверх бюджетированной цели."""
    instance = instance_of(objective)
    return BlackBoxView(
        n=instance.n,
        budget=objective.budget,
        evaluate=objective.evaluate,
        remaining=lambda: objective.remaining,
    )


def make_qd_view(objective: BudgetedObjective) -> QDView:
    """Построить представление QD поверх бюджетированной цели."""
    instance = instance_of(objective)
    tracked = tracked_evaluate(objective)

    def route_count(permutation: Permutation) -> int:
        tracked.require_evaluated(permutation)
        return len(instance.routes(permutation))

    return QDView(
        n=instance.n,
        budget=objective.budget,
        evaluate=tracked.evaluate,
        remaining=lambda: objective.remaining,
        route_count=route_count,
    )


def make_gray_box_view(objective: BudgetedObjective) -> GrayBoxView:
    """Построить представление gray-box поверх бюджетированной цели."""
    instance = instance_of(objective)
    tracked = tracked_evaluate(objective)

    def routes(permutation: Permutation) -> list[list[int]]:
        tracked.require_evaluated(permutation)
        return instance.routes(permutation)

    return GrayBoxView(
        n=instance.n,
        budget=objective.budget,
        evaluate=tracked.evaluate,
        remaining=lambda: objective.remaining,
        capacity=instance.capacity,
        node_q=instance.node_q,
        dist=instance.dist,
        depot_dist=instance.depot_dist,
        routes=routes,
    )
