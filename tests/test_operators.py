"""Тесты операторов мутации: результат всегда корректная перестановка."""

from __future__ import annotations

import random

import pytest

from cvrp_lab.operators import (
    GeometricRepeat,
    Insertion,
    Inversion,
    MutationOperator,
    OperatorMix,
    OrOpt,
    PoissonRepeat,
    ScrambleSegment,
    Swap,
    sample_poisson,
)

ALL_OPERATORS: list[MutationOperator] = [
    Inversion(),
    Inversion(max_length=5),
    Insertion(),
    Swap(),
    OrOpt(),
    ScrambleSegment(),
    OperatorMix(operators=(Insertion(), Swap()), weights=(1.0, 1.0)),
    GeometricRepeat(operator=Insertion()),
    PoissonRepeat(operator=Inversion(max_length=4), theta=2.5),
]


@pytest.mark.parametrize("operator", ALL_OPERATORS, ids=lambda op: type(op).__name__)
@pytest.mark.parametrize("n", [2, 3, 10, 101])
def test_operator_returns_permutation(operator: MutationOperator, n: int) -> None:
    """Результат мутации — перестановка той же длины и тех же элементов."""
    rng = random.Random(7)
    parent = list(range(n))
    rng.shuffle(parent)
    parent_copy = parent.copy()
    for unused_repeat in range(30):
        child = operator.apply(parent, rng)
        assert sorted(child) == list(range(n))
        assert parent == parent_copy, "Оператор не должен изменять родителя"


def test_operator_mix_validates_weights() -> None:
    """Несогласованные веса отклоняются при создании смеси."""
    with pytest.raises(ValueError, match="поровну"):
        OperatorMix(operators=(Swap(),), weights=(1.0, 2.0))
    with pytest.raises(ValueError, match="неотрицательны"):
        OperatorMix(operators=(Swap(),), weights=(-1.0,))


def test_sample_poisson_statistics() -> None:
    """Среднее выборки Пуассона близко к параметру theta."""
    rng = random.Random(123)
    theta = 3.0
    samples = [sample_poisson(theta, rng) for unused_index in range(20_000)]
    mean = sum(samples) / len(samples)
    assert abs(mean - theta) < 0.05
    assert min(samples) >= 0


def test_sample_poisson_zero_theta() -> None:
    """Нулевая и отрицательная интенсивность дают ноль применений."""
    rng = random.Random(1)
    assert sample_poisson(0.0, rng) == 0
    assert sample_poisson(-1.0, rng) == 0
