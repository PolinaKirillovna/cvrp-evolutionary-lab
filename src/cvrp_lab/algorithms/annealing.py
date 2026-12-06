"""Раздел 3.1: имитация отжига с калибровкой температуры по данным запуска.

Начальная температура не задаётся константой, а калибруется по наблюдаемым
ухудшениям: первые оценки образуют случайное блуждание, все его шаги
принимаются, а положительные приращения стоимости дают оценку масштаба
ландшафта. Температура T0 выбирается так, чтобы среднее наблюдаемое
ухудшение принималось с заданной вероятностью. Охлаждение геометрическое и
привязано к остатку бюджета: к последней оценке температура опускается до
заданной доли от T0. При застое (ни одного принятого решения за окно
наблюдения) температура повышается повторным нагревом.

Правила принятия: потомок не хуже текущего решения принимается всегда;
худший потомок с приращением Δ > 0 принимается с вероятностью exp(-Δ/T).
Все оценки, включая калибровочные, расходуют общий бюджет.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from math import exp, log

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

DEFAULT_CALIBRATION_SAMPLES = 30
DEFAULT_INITIAL_ACCEPTANCE = 0.5
DEFAULT_END_RATIO = 1e-3
DEFAULT_REHEAT_FACTOR = 20.0
FALLBACK_TEMPERATURE = 1.0


def default_annealing_operator() -> MutationOperator:
    """Смесь операторов по умолчанию для отжига."""
    return OperatorMix(
        operators=(Inversion(), Insertion(), OrOpt()),
        weights=(1.0, 1.0, 1.0),
    )


@dataclass(frozen=True)
class AnnealingConfig:
    """Параметры имитации отжига.

    Attributes:
        calibration_samples: Число шагов случайного блуждания для калибровки T0.
        initial_acceptance: Целевая вероятность принятия среднего ухудшения
            сразу после калибровки.
        end_ratio: Отношение конечной температуры к T0 при полном бюджете.
        stagnation_window: Число подряд не принятых потомков до повторного
            нагрева; ``None`` — окно равно max(100, n/2).
        reheat_factor: Во сколько раз поднимается температура при нагреве
            (не выше T0).
        operator: Оператор мутации.
    """

    calibration_samples: int = DEFAULT_CALIBRATION_SAMPLES
    initial_acceptance: float = DEFAULT_INITIAL_ACCEPTANCE
    end_ratio: float = DEFAULT_END_RATIO
    stagnation_window: int | None = None
    reheat_factor: float = DEFAULT_REHEAT_FACTOR
    operator: MutationOperator = field(default_factory=default_annealing_operator)

    def __post_init__(self) -> None:
        """Проверить области допустимых значений параметров."""
        if not 0 < self.initial_acceptance < 1:
            raise ValueError("initial_acceptance должен лежать в (0, 1)")
        if not 0 < self.end_ratio < 1:
            raise ValueError("end_ratio должен лежать в (0, 1)")
        if self.calibration_samples < 1:
            raise ValueError("calibration_samples должен быть положительным")
        if self.reheat_factor <= 1:
            raise ValueError("reheat_factor должен быть больше единицы")


class SimulatedAnnealing(BlackBoxAlgorithm):
    """Имитация отжига с калибровкой T0 и охлаждением по бюджету."""

    def __init__(self, config: AnnealingConfig | None = None) -> None:
        """Создать алгоритм с конфигурацией по умолчанию или заданной."""
        self.config = config if config is not None else AnnealingConfig()

    def calibrate(
        self,
        view: BlackBoxView,
        rng: random.Random,
        start: list[int],
        start_cost: float,
    ) -> tuple[float, list[int], float]:
        """Случайное блуждание: оценить T0 и вернуть точку, где оно закончилось."""
        config = self.config
        current, current_cost = start, start_cost
        worsenings: list[float] = []
        for unused_step in range(config.calibration_samples):
            candidate = config.operator.apply(current, rng)
            candidate_cost = view.evaluate(candidate)
            if candidate_cost > current_cost:
                worsenings.append(candidate_cost - current_cost)
            current, current_cost = candidate, candidate_cost
        if worsenings:
            scale = sum(worsenings) / len(worsenings)
            initial_temperature = scale / log(1.0 / config.initial_acceptance)
        else:
            initial_temperature = FALLBACK_TEMPERATURE
        return initial_temperature, current, current_cost

    def search(self, view: BlackBoxView, rng: random.Random) -> None:
        """Запустить отжиг до исчерпания бюджета."""
        config = self.config
        window = (
            config.stagnation_window
            if config.stagnation_window is not None
            else max(100, view.n // 2)
        )
        start = list(range(view.n))
        rng.shuffle(start)
        try:
            start_cost = view.evaluate(start)
            temperature, current, current_cost = self.calibrate(view, rng, start, start_cost)
            initial_temperature = temperature
            remaining = view.remaining()
            if remaining <= 0:
                return
            cooling = config.end_ratio ** (1.0 / remaining)
            rejected_in_row = 0
            while True:
                candidate = config.operator.apply(current, rng)
                candidate_cost = view.evaluate(candidate)
                delta = candidate_cost - current_cost
                accept = delta <= 0 or (
                    temperature > 0 and rng.random() < exp(-delta / temperature)
                )
                if accept:
                    current, current_cost = candidate, candidate_cost
                    rejected_in_row = 0
                else:
                    rejected_in_row += 1
                temperature *= cooling
                if rejected_in_row >= window:
                    temperature = min(initial_temperature, temperature * config.reheat_factor)
                    rejected_in_row = 0
        except BudgetExhausted:
            return
