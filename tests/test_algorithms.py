"""Smoke-тесты алгоритмов: малый бюджет, воспроизводимость, учёт оценок."""

from __future__ import annotations

import pytest

from cvrp_lab.algorithms import run_algorithm
from cvrp_lab.course import OptimizationResult, load_instance
from cvrp_lab.registry import SPECS, AlgorithmSpec, spec_by_name

INSTANCE_NAME = "X-n101-k25"
SMOKE_BUDGET = 400
SMOKE_SEED = 2026

OWN_SPECS = [spec for spec in SPECS if spec.factory is not None]


def smoke_run(spec: AlgorithmSpec, seed: int = SMOKE_SEED) -> OptimizationResult:
    """Выполнить короткий запуск алгоритма из реестра."""
    assert spec.factory is not None
    instance = load_instance(INSTANCE_NAME)
    return run_algorithm(
        instance,
        spec.factory(),
        budget=SMOKE_BUDGET,
        seed=seed,
        backend="python",
    )


@pytest.mark.parametrize("spec", OWN_SPECS, ids=lambda spec: spec.name)
def test_algorithm_spends_whole_budget(spec: AlgorithmSpec) -> None:
    """Алгоритм использует весь бюджет и возвращает корректную перестановку."""
    result = smoke_run(spec)
    assert result.evaluations == SMOKE_BUDGET
    assert len(result.history) == SMOKE_BUDGET
    assert sorted(result.best_permutation) == list(range(100))
    assert result.best_cost == min(result.history)


@pytest.mark.parametrize("spec", OWN_SPECS, ids=lambda spec: spec.name)
def test_algorithm_is_reproducible(spec: AlgorithmSpec) -> None:
    """Два запуска с одинаковым seed дают одинаковую историю оценок."""
    first = smoke_run(spec)
    second = smoke_run(spec)
    assert list(first.history) == list(second.history)
    assert first.best_permutation == second.best_permutation


def test_different_seeds_differ() -> None:
    """Разные seed дают разные траектории (на примере LAHC)."""
    spec = spec_by_name("lahc")
    first = smoke_run(spec, seed=1)
    second = smoke_run(spec, seed=2)
    assert list(first.history) != list(second.history)


def test_map_elites_builds_archive() -> None:
    """MAP-Elites наполняет архив и ведёт след заполненности."""
    spec = spec_by_name("map-elites")
    assert spec.factory is not None
    instance = load_instance(INSTANCE_NAME)
    algorithm = spec.factory()
    run_algorithm(instance, algorithm, budget=SMOKE_BUDGET, seed=3, backend="python")
    archive = algorithm.archive  # type: ignore[attr-defined]
    trace = algorithm.trace  # type: ignore[attr-defined]
    assert archive
    assert all(cell >= 1 for cell in archive)
    assert trace
    assert trace[-1].filled_cells == len(archive)


def test_adaptive_ea_records_theta_trace() -> None:
    """Адаптивный ЭА сохраняет след θ по ходу запуска."""
    spec = spec_by_name("adaptive-ea")
    assert spec.factory is not None
    instance = load_instance(INSTANCE_NAME)
    algorithm = spec.factory()
    run_algorithm(instance, algorithm, budget=SMOKE_BUDGET, seed=4, backend="python")
    trace = algorithm.theta_trace  # type: ignore[attr-defined]
    assert trace
    thetas = {theta for unused_evaluation, theta in trace}
    assert len(thetas) > 1, "θ должен меняться в ходе адаптации"
