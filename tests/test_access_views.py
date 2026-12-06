"""Тесты представлений доступа: разрешённые и запрещённые операции."""

from __future__ import annotations

import random

import pytest

from cvrp_lab.access import (
    NotEvaluatedError,
    make_black_box_view,
    make_gray_box_view,
    make_qd_view,
)
from cvrp_lab.course import BudgetedObjective, load_instance

INSTANCE_NAME = "X-n101-k25"
SMALL_BUDGET = 50


def fresh_objective() -> BudgetedObjective:
    """Создать бюджетированную цель на небольшом экземпляре."""
    instance = load_instance(INSTANCE_NAME)
    return BudgetedObjective(instance, SMALL_BUDGET, backend="python")


def random_permutation(n: int, seed: int) -> list[int]:
    """Случайная перестановка клиентов для тестов."""
    permutation = list(range(n))
    random.Random(seed).shuffle(permutation)
    return permutation


def test_black_box_view_exposes_only_allowed_fields() -> None:
    """В black-box нет данных экземпляра: ни расстояний, ни запросов."""
    view = make_black_box_view(fresh_objective())
    assert view.n == 100
    assert view.budget == SMALL_BUDGET
    for forbidden in ("dist", "depot_dist", "node_q", "capacity", "routes", "route_count"):
        with pytest.raises(AttributeError):
            getattr(view, forbidden)


def test_black_box_view_counts_budget() -> None:
    """Каждая оценка уменьшает остаток бюджета ровно на единицу."""
    view = make_black_box_view(fresh_objective())
    permutation = random_permutation(view.n, seed=1)
    before = view.remaining()
    value = view.evaluate(permutation)
    assert value > 0
    assert view.remaining() == before - 1


def test_qd_view_route_count_requires_evaluation() -> None:
    """Число маршрутов доступно только для уже оценённой перестановки."""
    view = make_qd_view(fresh_objective())
    evaluated = random_permutation(view.n, seed=2)
    other = random_permutation(view.n, seed=3)
    view.evaluate(evaluated)
    assert view.route_count(evaluated) >= 1
    with pytest.raises(NotEvaluatedError):
        view.route_count(other)


def test_qd_view_route_count_does_not_spend_budget() -> None:
    """Запрос числа маршрутов не расходует бюджет."""
    view = make_qd_view(fresh_objective())
    permutation = random_permutation(view.n, seed=4)
    view.evaluate(permutation)
    remaining = view.remaining()
    view.route_count(permutation)
    assert view.remaining() == remaining


def test_qd_view_hides_instance_data() -> None:
    """В QD-режиме данные экземпляра по-прежнему недоступны."""
    view = make_qd_view(fresh_objective())
    for forbidden in ("dist", "depot_dist", "node_q", "capacity", "routes"):
        with pytest.raises(AttributeError):
            getattr(view, forbidden)


def test_gray_box_view_exposes_instance_data() -> None:
    """В gray-box доступны расстояния, запросы и вместимость."""
    objective = fresh_objective()
    view = make_gray_box_view(objective)
    assert view.capacity > 0
    assert len(view.node_q) == view.n
    assert len(view.dist) == view.n
    assert len(view.depot_dist) == view.n


def test_gray_box_routes_requires_evaluation() -> None:
    """Маршруты доступны только для уже оценённой перестановки."""
    view = make_gray_box_view(fresh_objective())
    permutation = random_permutation(view.n, seed=5)
    with pytest.raises(NotEvaluatedError):
        view.routes(permutation)
    cost = view.evaluate(permutation)
    routes = view.routes(permutation)
    assert sorted(node for route in routes for node in route) == list(range(view.n))
    assert cost > 0


def test_views_are_frozen() -> None:
    """Представления неизменяемы: подменить поле нельзя."""
    view = make_black_box_view(fresh_objective())
    with pytest.raises(AttributeError):
        view.n = 1  # type: ignore[misc]
