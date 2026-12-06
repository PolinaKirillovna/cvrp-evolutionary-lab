"""Раздел 3.5: алгоритм для режима black-box против OnePlusOneEA.

Основа — поиск с запоздалым принятием (late acceptance hill climbing,
LAHC): кандидат принимается, если он не хуже текущего решения или не хуже
решения, которое было текущим L шагов назад. Такое правило принимает
умеренные ухудшения, пока общий уровень стоимости снижается, и не требует
расписания температуры, как отжиг.

Отличия от прототипа, дающие преимущество при бюджете 100n:

* локальная смесь операторов (вставка, or-opt, короткая инверсия) вместо
  каскада длинных инверсий: потомок ближе к родителю, полезные фрагменты
  маршрутов не разрушаются;
* редкая длинная инверсия в смеси даёт диверсификацию без полного рестарта;
* при затяжном застое поиск возобновляется не со случайной перестановки,
  а с возмущённой копии лучшего решения запуска.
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

DEFAULT_HISTORY_MINIMUM = 50
DEFAULT_INVERSION_CAP = 16
DEFAULT_LONG_INVERSION_WEIGHT = 0.2
DEFAULT_PERTURBATION_STRENGTH = 6
DEFAULT_RESTART_PATIENCE_FACTOR = 10


def default_local_mix(inversion_cap: int = DEFAULT_INVERSION_CAP) -> MutationOperator:
    """Локальная смесь операторов с редкой длинной инверсией."""
    return OperatorMix(
        operators=(
            Insertion(),
            OrOpt(),
            Inversion(max_length=inversion_cap),
            Inversion(),
        ),
        weights=(1.0, 1.0, 1.0, DEFAULT_LONG_INVERSION_WEIGHT),
    )


@dataclass(frozen=True)
class LahcConfig:
    """Параметры LAHC.

    Attributes:
        history_length: Длина истории L; ``None`` — max(50, n).
        operator: Оператор мутации.
        restart_patience_factor: Множитель n в пороге перезапуска от лучшего
            решения; ``None`` отключает перезапуски.
        perturbation_strength: Число случайных or-opt ходов при перезапуске
            из лучшего решения.
    """

    history_length: int | None = None
    operator: MutationOperator = field(default_factory=default_local_mix)
    restart_patience_factor: int | None = DEFAULT_RESTART_PATIENCE_FACTOR
    perturbation_strength: int = DEFAULT_PERTURBATION_STRENGTH

    def __post_init__(self) -> None:
        """Проверить области допустимых значений параметров."""
        if self.history_length is not None and self.history_length < 1:
            raise ValueError("history_length должен быть положительным")
        if self.perturbation_strength < 1:
            raise ValueError("perturbation_strength должен быть положительным")
        if self.restart_patience_factor is not None and self.restart_patience_factor < 1:
            raise ValueError("restart_patience_factor должен быть положительным")


class LateAcceptanceHillClimbing(BlackBoxAlgorithm):
    """LAHC с локальной смесью операторов и перезапуском от лучшего."""

    def __init__(self, config: LahcConfig | None = None) -> None:
        """Создать алгоритм с конфигурацией по умолчанию или заданной."""
        self.config = config if config is not None else LahcConfig()
        self.perturbation = OrOpt()

    def perturb(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Возмутить решение несколькими or-opt ходами."""
        child = permutation
        for unused_step in range(self.config.perturbation_strength):
            child = self.perturbation.apply(child, rng)
        return child

    def search(self, view: BlackBoxView, rng: random.Random) -> None:
        """Запустить LAHC до исчерпания бюджета."""
        config = self.config
        history_length = (
            config.history_length
            if config.history_length is not None
            else max(DEFAULT_HISTORY_MINIMUM, view.n)
        )
        patience = (
            None
            if config.restart_patience_factor is None
            else max(100, config.restart_patience_factor * view.n)
        )

        current = list(range(view.n))
        rng.shuffle(current)
        try:
            current_cost = view.evaluate(current)
            best, best_cost = current, current_cost
            history = [current_cost] * history_length
            step = 0
            since_best = 0
            while True:
                if patience is not None and since_best >= patience:
                    current = self.perturb(best, rng)
                    current_cost = view.evaluate(current)
                    history = [max(current_cost, best_cost)] * history_length
                    since_best = 0
                    continue
                candidate = config.operator.apply(current, rng)
                candidate_cost = view.evaluate(candidate)
                slot = step % history_length
                if candidate_cost <= current_cost or candidate_cost <= history[slot]:
                    current, current_cost = candidate, candidate_cost
                history[slot] = min(history[slot], current_cost)
                if current_cost < best_cost:
                    best, best_cost = current, current_cost
                    since_best = 0
                else:
                    since_best += 1
                step += 1
        except BudgetExhausted:
            return
