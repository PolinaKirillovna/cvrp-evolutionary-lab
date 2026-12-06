"""Операторы мутации на перестановках.

Каждый оператор получает перестановку и генератор случайных чисел, а
возвращает новую перестановку, не изменяя исходную. Операторы ничего не
знают о задаче и о бюджете: это чистые преобразования списков индексов.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import exp

DEFAULT_SHORT_SEGMENT = 8
DEFAULT_BLOCK_LIMIT = 3
POISSON_SAMPLE_LIMIT = 10_000


class MutationOperator(ABC):
    """Оператор мутации перестановки."""

    @abstractmethod
    def apply(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Вернуть новую перестановку, полученную одной мутацией."""


@dataclass(frozen=True)
class Inversion(MutationOperator):
    """Инверсия случайного отрезка, как в прототипах курса.

    Attributes:
        max_length: Наибольшая длина инвертируемого отрезка; ``None`` —
            без ограничения (концы отрезка выбираются равномерно).
    """

    max_length: int | None = None

    def apply(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Инвертировать случайный отрезок перестановки."""
        n = len(permutation)
        child = permutation.copy()
        if self.max_length is None:
            left, right = sorted((rng.randrange(n), rng.randrange(n)))
        else:
            length = rng.randint(2, max(2, min(self.max_length, n)))
            left = rng.randrange(n - length + 1)
            right = left + length - 1
        child[left : right + 1] = reversed(child[left : right + 1])
        return child


@dataclass(frozen=True)
class Insertion(MutationOperator):
    """Перенос одного клиента на случайную позицию."""

    def apply(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Извлечь случайный элемент и вставить его в случайное место."""
        n = len(permutation)
        child = permutation.copy()
        source = rng.randrange(n)
        node = child.pop(source)
        child.insert(rng.randrange(n), node)
        return child


@dataclass(frozen=True)
class Swap(MutationOperator):
    """Обмен двух случайных клиентов местами."""

    def apply(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Поменять местами два случайных элемента."""
        n = len(permutation)
        child = permutation.copy()
        first, second = rng.randrange(n), rng.randrange(n)
        child[first], child[second] = child[second], child[first]
        return child


@dataclass(frozen=True)
class OrOpt(MutationOperator):
    """Перенос короткого блока подряд идущих клиентов, иногда с разворотом.

    Attributes:
        block_limit: Наибольшая длина переносимого блока.
        reversal_probability: Вероятность развернуть блок при переносе.
    """

    block_limit: int = DEFAULT_BLOCK_LIMIT
    reversal_probability: float = 0.5

    def apply(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Вырезать блок длины 1..block_limit и вставить в случайное место."""
        n = len(permutation)
        child = permutation.copy()
        length = rng.randint(1, min(self.block_limit, n - 1))
        start = rng.randrange(n - length + 1)
        block = child[start : start + length]
        del child[start : start + length]
        if rng.random() < self.reversal_probability:
            block.reverse()
        position = rng.randrange(len(child) + 1)
        child[position:position] = block
        return child


@dataclass(frozen=True)
class ScrambleSegment(MutationOperator):
    """Случайное перемешивание короткого отрезка.

    Attributes:
        max_length: Наибольшая длина перемешиваемого отрезка.
    """

    max_length: int = DEFAULT_SHORT_SEGMENT

    def apply(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Перемешать случайный отрезок длины 2..max_length."""
        n = len(permutation)
        child = permutation.copy()
        length = rng.randint(2, max(2, min(self.max_length, n)))
        start = rng.randrange(n - length + 1)
        segment = child[start : start + length]
        rng.shuffle(segment)
        child[start : start + length] = segment
        return child


@dataclass(frozen=True)
class OperatorMix(MutationOperator):
    """Смесь операторов: на каждую мутацию один оператор по весам.

    Attributes:
        operators: Операторы смеси.
        weights: Неотрицательные веса выбора; длины совпадают.
    """

    operators: tuple[MutationOperator, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        """Проверить согласованность операторов и весов."""
        if len(self.operators) != len(self.weights) or not self.operators:
            raise ValueError("Операторов и весов должно быть поровну и не меньше одного")
        if any(weight < 0 for weight in self.weights) or sum(self.weights) <= 0:
            raise ValueError("Веса должны быть неотрицательны и не все равны нулю")

    def apply(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Выбрать оператор пропорционально весам и применить его."""
        operator = rng.choices(self.operators, weights=self.weights, k=1)[0]
        return operator.apply(permutation, rng)


@dataclass(frozen=True)
class GeometricRepeat(MutationOperator):
    """Несколько применений оператора: число подчинено геометрическому закону.

    Число применений K имеет распределение Pr(K = k) = 2^{-k}, k >= 1, как у
    прототипов курса.

    Attributes:
        operator: Базовый оператор.
    """

    operator: MutationOperator

    def apply(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Применять оператор, пока монета выпадает «ещё раз»."""
        child = self.operator.apply(permutation, rng)
        while rng.randrange(2):
            child = self.operator.apply(child, rng)
        return child


@dataclass(frozen=True)
class PoissonRepeat(MutationOperator):
    """Несколько применений оператора: число из распределения Пуассона.

    Используется усечение снизу до единицы: нулевое число применений дало бы
    копию родителя и потратило бы оценку впустую.

    Attributes:
        operator: Базовый оператор.
        theta: Параметр интенсивности (среднее число применений до усечения).
    """

    operator: MutationOperator
    theta: float

    def apply(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Применить оператор max(1, Poisson(theta)) раз."""
        repeats = max(1, sample_poisson(self.theta, rng))
        child = permutation
        for unused_step in range(repeats):
            child = self.operator.apply(child, rng)
        return child


def sample_poisson(theta: float, rng: random.Random) -> int:
    """Выборка из распределения Пуассона методом инверсии (theta <= ~700)."""
    if theta <= 0:
        return 0
    probability = exp(-theta)
    cumulative = probability
    uniform = rng.random()
    count = 0
    while uniform > cumulative and count < POISSON_SAMPLE_LIMIT:
        count += 1
        probability *= theta / count
        cumulative += probability
    return count
