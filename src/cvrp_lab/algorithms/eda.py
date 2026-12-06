"""Раздел 3.3: EDA на перестановках с гистограммными моделями.

Реализованы две вероятностные модели из семейства Цуцуи:

* **Гистограмма рёбер** (EHBSA): матрица частот смежности клиентов в
  популяции. Модель отражает, какие клиенты часто идут подряд, что близко
  к структуре стоимости CVRP, зависящей от длин рёбер.
* **Гистограмма позиций** (NHBSA): частоты «клиент стоит на позиции»;
  это univariate marginal модель в духе UMDA, перенесённая на перестановки.

Обе модели используют шаблонное сэмплирование (вариант WT): потомок
получается из случайного родителя-шаблона пересэмплированием одного
случайного отрезка по модели. При малом бюджете 100n полное сэмплирование
перестановки разрушает слишком много, а шаблонный вариант действует как
управляемая моделью мутация. Замещение стационарное: потомок соревнуется со
своим шаблоном, гистограмма обновляется инкрементально.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from cvrp_lab.access import BlackBoxView
from cvrp_lab.algorithms.base import BlackBoxAlgorithm
from cvrp_lab.course import BudgetExhausted

DEFAULT_POPULATION_SIZE = 20
DEFAULT_BIAS_RATIO = 0.04
DEFAULT_SEGMENT_FRACTION = 0.2
DEFAULT_SEGMENT_CAP = 60
MINIMUM_SEGMENT = 3
MINIMUM_POPULATION = 2

Histogram = NDArray[np.float64]


class EdaModel(Enum):
    """Вид вероятностной модели EDA."""

    EDGE = "edge"
    NODE = "node"


@dataclass(frozen=True)
class EdaConfig:
    """Параметры EDA.

    Attributes:
        model: Вид модели: гистограмма рёбер или позиций.
        population_size: Размер популяции.
        bias_ratio: Доля равномерного смещения в гистограмме; сглаживание
            не даёт вероятностям обнуляться (аналог B_ratio у Цуцуи).
        segment_fraction: Доля перестановки, пересэмплируемая за один шаг.
        segment_cap: Верхняя граница длины пересэмплируемого отрезка.
    """

    model: EdaModel = EdaModel.EDGE
    population_size: int = DEFAULT_POPULATION_SIZE
    bias_ratio: float = DEFAULT_BIAS_RATIO
    segment_fraction: float = DEFAULT_SEGMENT_FRACTION
    segment_cap: int = DEFAULT_SEGMENT_CAP

    def __post_init__(self) -> None:
        """Проверить области допустимых значений параметров."""
        if self.population_size < MINIMUM_POPULATION:
            raise ValueError("population_size должен быть не меньше двух")
        if self.bias_ratio <= 0:
            raise ValueError("bias_ratio должен быть положительным")
        if not 0 < self.segment_fraction <= 1:
            raise ValueError("segment_fraction должен лежать в (0, 1]")
        if self.segment_cap < MINIMUM_SEGMENT:
            raise ValueError(f"segment_cap должен быть не меньше {MINIMUM_SEGMENT}")


def edge_increments(permutation: list[int]) -> list[tuple[int, int]]:
    """Пары соседних клиентов гигантского тура (без замыкания в цикл)."""
    return list(pairwise(permutation))


class HistogramEda(BlackBoxAlgorithm):
    """EDA с гистограммой рёбер или позиций и шаблонным сэмплированием."""

    def __init__(self, config: EdaConfig | None = None) -> None:
        """Создать алгоритм с конфигурацией по умолчанию или заданной."""
        self.config = config if config is not None else EdaConfig()

    def add_individual(self, histogram: Histogram, permutation: list[int], sign: float) -> None:
        """Добавить или убрать вклад перестановки в гистограмму."""
        if self.config.model is EdaModel.EDGE:
            for left, right in edge_increments(permutation):
                histogram[left, right] += sign
                histogram[right, left] += sign
        else:
            histogram[np.arange(len(permutation)), permutation] += sign

    def sample_segment_edge(
        self,
        histogram: Histogram,
        child: list[int],
        start: int,
        length: int,
        rng: random.Random,
    ) -> None:
        """Переупорядочить отрезок child[start:start+length] по модели рёбер."""
        segment = child[start : start + length]
        candidates = np.array(segment, dtype=np.int64)
        previous = child[start - 1] if start > 0 else None
        position = start
        while candidates.size > 1:
            if previous is None:
                index = rng.randrange(candidates.size)
            else:
                weights = histogram[previous, candidates]
                total = float(weights.sum())
                if total <= 0:
                    index = rng.randrange(candidates.size)
                else:
                    threshold = rng.random() * total
                    index = int(np.searchsorted(np.cumsum(weights), threshold))
                    index = min(index, candidates.size - 1)
            chosen = int(candidates[index])
            child[position] = chosen
            previous = chosen
            position += 1
            candidates[index] = candidates[-1]
            candidates = candidates[:-1]
        if candidates.size == 1:
            child[position] = int(candidates[0])

    def sample_segment_node(
        self,
        histogram: Histogram,
        child: list[int],
        start: int,
        length: int,
        rng: random.Random,
    ) -> None:
        """Переупорядочить отрезок child[start:start+length] по модели позиций."""
        segment = child[start : start + length]
        candidates = np.array(segment, dtype=np.int64)
        for position in range(start, start + length - 1):
            weights = histogram[position, candidates]
            total = float(weights.sum())
            if total <= 0:
                index = rng.randrange(candidates.size)
            else:
                threshold = rng.random() * total
                index = int(np.searchsorted(np.cumsum(weights), threshold))
                index = min(index, candidates.size - 1)
            child[position] = int(candidates[index])
            candidates[index] = candidates[-1]
            candidates = candidates[:-1]
        child[start + length - 1] = int(candidates[0])

    def search(self, view: BlackBoxView, rng: random.Random) -> None:
        """Запустить стационарный EDA до исчерпания бюджета."""
        config = self.config
        n = view.n
        population_size = min(config.population_size, max(2, view.budget // 4))
        length_limit = min(
            config.segment_cap, max(MINIMUM_SEGMENT, int(config.segment_fraction * n)), n
        )
        bias = config.bias_ratio * population_size / n
        histogram: Histogram = np.full((n, n), bias, dtype=np.float64)

        population: list[list[int]] = []
        costs: list[float] = []
        try:
            for unused_index in range(population_size):
                permutation = list(range(n))
                rng.shuffle(permutation)
                costs.append(view.evaluate(permutation))
                population.append(permutation)
                self.add_individual(histogram, permutation, 1.0)

            while True:
                template_index = rng.randrange(population_size)
                child = population[template_index].copy()
                if length_limit > MINIMUM_SEGMENT:
                    length = rng.randint(MINIMUM_SEGMENT, length_limit)
                else:
                    length = min(MINIMUM_SEGMENT, n)
                start = rng.randrange(n - length + 1)
                if config.model is EdaModel.EDGE:
                    self.sample_segment_edge(histogram, child, start, length, rng)
                else:
                    self.sample_segment_node(histogram, child, start, length, rng)
                child_cost = view.evaluate(child)
                if child_cost <= costs[template_index]:
                    self.add_individual(histogram, population[template_index], -1.0)
                    self.add_individual(histogram, child, 1.0)
                    population[template_index] = child
                    costs[template_index] = child_cost
        except BudgetExhausted:
            return
