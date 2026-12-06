"""Тесты статистических процедур сравнения."""

from __future__ import annotations

from cvrp_lab.analysis.stats import (
    aggregate,
    compare_on_instance,
    holm_adjust,
    vargha_delaney_a12,
)


def test_a12_extremes_and_ties() -> None:
    """A12 равен 1 при полном доминировании, 0.5 при равенстве."""
    assert vargha_delaney_a12([1.0, 2.0], [3.0, 4.0]) == 1.0
    assert vargha_delaney_a12([3.0, 4.0], [1.0, 2.0]) == 0.0
    assert vargha_delaney_a12([5.0], [5.0]) == 0.5


def test_holm_adjustment_monotone() -> None:
    """Поправка Холма не уменьшает p и сохраняет порядок."""
    comparisons = [
        compare_on_instance("a", [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]),
        compare_on_instance("b", [1.9, 2.0, 2.1], [2.0, 2.0, 2.0]),
    ]
    adjusted = holm_adjust(comparisons)
    for before, after in zip(comparisons, adjusted, strict=True):
        assert after.p_holm >= before.p_value
    assert adjusted[0].p_holm <= adjusted[1].p_holm


def test_compare_on_instance_detects_improvement() -> None:
    """Явное улучшение даёт малое p, большое A12 и отрицательную разность."""
    new_values = [10.0, 11.0, 9.0, 10.5, 9.5] * 4
    base_values = [20.0, 21.0, 19.0, 20.5, 19.5] * 4
    comparison = compare_on_instance("x", new_values, base_values)
    assert comparison.p_value < 1e-6
    assert comparison.a12 == 1.0
    assert comparison.median_diff < 0
    assert comparison.diff_low <= comparison.median_diff <= comparison.diff_high


def test_aggregate_counts_significant() -> None:
    """Сводка учитывает значимые экземпляры и медиану улучшения."""
    comparisons = holm_adjust(
        [
            compare_on_instance(
                name,
                [10.0 + shift for shift in (0.0, 0.1, -0.1, 0.2, -0.2) * 4],
                [12.0 + shift for shift in (0.0, 0.1, -0.1, 0.2, -0.2) * 4],
            )
            for name in ("a", "b", "c")
        ]
    )
    summary = aggregate(comparisons)
    assert summary.significant_instances == 3
    assert summary.total_instances == 3
    assert summary.median_improvement_percent > 15.0
    assert summary.wilcoxon_p < 0.2
