"""Раздел 3.2: (1+1)-ЭА с адаптацией интенсивности мутации.

Интенсивность мутации — число инверсий R, выбираемое из распределения
Пуассона с параметром θ и усечённое снизу до единицы: при R = 0 потомок
совпал бы с родителем и оценка пропала бы впустую. Параметр θ адаптируется
правилом одной пятой: успех (потомок строго лучше) увеличивает θ, неудача —
уменьшает, причём показатель уменьшения в четыре раза слабее показателя
увеличения, поэтому равновесие достигается при доле успеха один к пяти.

Вариант с фиксированным шагом использует то же самое распределение с
постоянным θ; это честная база для сравнения адаптации.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from cvrp_lab.access import BlackBoxView
from cvrp_lab.algorithms.base import BlackBoxAlgorithm
from cvrp_lab.course import BudgetExhausted
from cvrp_lab.operators import Inversion, sample_poisson

DEFAULT_INITIAL_THETA = 2.0
DEFAULT_SUCCESS_FACTOR = 1.5
DEFAULT_THETA_MIN = 1.0
ONE_FIFTH_EXPONENT = 0.25


@dataclass(frozen=True)
class AdaptiveConfig:
    """Параметры адаптивного (1+1)-ЭА.

    Attributes:
        initial_theta: Начальное значение θ.
        success_factor: Множитель θ при успехе; при неудаче θ делится на
            success_factor в степени 1/4 (правило одной пятой).
        theta_min: Нижняя граница θ.
        theta_max_fraction: Верхняя граница θ как доля от числа клиентов.
        adapt: Включена ли адаптация; при False θ постоянен.
        restart_patience_factor: Множитель n в пороге рестарта; порог равен
            max(100, factor * n), как у прототипов курса.
    """

    initial_theta: float = DEFAULT_INITIAL_THETA
    success_factor: float = DEFAULT_SUCCESS_FACTOR
    theta_min: float = DEFAULT_THETA_MIN
    theta_max_fraction: float = 0.25
    adapt: bool = True
    restart_patience_factor: int = 5

    def __post_init__(self) -> None:
        """Проверить области допустимых значений параметров."""
        if self.initial_theta < self.theta_min:
            raise ValueError("initial_theta не может быть меньше theta_min")
        if self.success_factor <= 1:
            raise ValueError("success_factor должен быть больше единицы")
        if not 0 < self.theta_max_fraction <= 1:
            raise ValueError("theta_max_fraction должен лежать в (0, 1]")


class AdaptiveOnePlusOne(BlackBoxAlgorithm):
    """(1+1)-ЭА с пуассоновским числом инверсий и правилом одной пятой.

    Attributes:
        theta_trace: Пары (номер оценки, θ) после каждой оценки потомка;
            заполняется в ходе запуска для графиков раздела 3.2.
    """

    def __init__(self, config: AdaptiveConfig | None = None) -> None:
        """Создать алгоритм и пустой след θ."""
        self.config = config if config is not None else AdaptiveConfig()
        self.theta_trace: list[tuple[int, float]] = []
        self.inversion = Inversion()

    def mutate(self, parent: list[int], theta: float, rng: random.Random) -> list[int]:
        """Применить max(1, Poisson(theta)) случайных инверсий."""
        repeats = max(1, sample_poisson(theta, rng))
        child = parent
        for unused_step in range(repeats):
            child = self.inversion.apply(child, rng)
        return child

    def search(self, view: BlackBoxView, rng: random.Random) -> None:
        """Запустить (1+1)-поиск с адаптацией θ до исчерпания бюджета."""
        config = self.config
        self.theta_trace = []
        theta_max = max(config.theta_min, config.theta_max_fraction * view.n)
        patience = max(100, config.restart_patience_factor * view.n)
        failure_factor = config.success_factor**ONE_FIFTH_EXPONENT

        theta = config.initial_theta
        evaluations = 0
        parent = list(range(view.n))
        rng.shuffle(parent)
        try:
            parent_cost = view.evaluate(parent)
            evaluations += 1
            stagnant = 0
            while True:
                if stagnant >= patience:
                    parent = list(range(view.n))
                    rng.shuffle(parent)
                    parent_cost = view.evaluate(parent)
                    evaluations += 1
                    stagnant = 0
                    theta = config.initial_theta
                    continue
                child = self.mutate(parent, theta, rng)
                child_cost = view.evaluate(child)
                evaluations += 1
                success = child_cost < parent_cost
                if config.adapt:
                    if success:
                        theta = min(theta * config.success_factor, theta_max)
                    else:
                        theta = max(theta / failure_factor, config.theta_min)
                self.theta_trace.append((evaluations, theta))
                if success:
                    stagnant = 0
                else:
                    stagnant += 1
                if child_cost <= parent_cost:
                    parent, parent_cost = child, child_cost
        except BudgetExhausted:
            return
