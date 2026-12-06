"""Статистические процедуры сравнения алгоритмов.

Сравнение на одном экземпляре: односторонний критерий Манна — Уитни
(гипотеза H1: новый алгоритм стохастически даёт меньшие Q_B, чем прототип),
величина эффекта A12 Варги — Делани и разность медиан с бутстреп-доверительным
интервалом. Поправка на множественность по экземплярам — метод Холма.

Сводное сравнение по всем экземплярам: критерий знаковых рангов Уилкоксона
по парам медиан на экземплярах и медиана относительного улучшения.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import median

from scipy import stats

BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 20262027
CONFIDENCE = 0.95


@dataclass(frozen=True)
class InstanceComparison:
    """Итог сравнения двух алгоритмов на одном экземпляре.

    Attributes:
        instance: Имя экземпляра.
        p_value: Односторонний p-критерий Манна — Уитни (меньше — лучше).
        p_holm: p-значение после поправки Холма (заполняется позже).
        a12: Вероятность того, что запуск нового алгоритма лучше запуска
            прототипа (меньшие Q_B лучше); 0.5 — нет эффекта.
        median_new: Медиана Q_B нового алгоритма.
        median_base: Медиана Q_B прототипа.
        median_diff: Разность медиан (новый минус прототип; меньше нуля —
            улучшение).
        diff_low: Нижняя граница бутстреп-интервала разности медиан.
        diff_high: Верхняя граница бутстреп-интервала разности медиан.
    """

    instance: str
    p_value: float
    p_holm: float
    a12: float
    median_new: float
    median_base: float
    median_diff: float
    diff_low: float
    diff_high: float


def vargha_delaney_a12(new_values: list[float], base_values: list[float]) -> float:
    """A12: вероятность, что значение нового алгоритма меньше значения прототипа.

    Для метрики «меньше — лучше» возвращается P(new < base) + 0.5 P(new = base),
    поэтому значения больше 0.5 означают преимущество нового алгоритма.
    """
    wins = 0.0
    for new_value in new_values:
        for base_value in base_values:
            if new_value < base_value:
                wins += 1.0
            elif new_value == base_value:
                wins += 0.5
    return wins / (len(new_values) * len(base_values))


def bootstrap_median_diff(
    new_values: list[float],
    base_values: list[float],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Процентильный бутстреп-интервал для разности медиан (новый - прототип)."""
    rng = random.Random(seed)
    diffs: list[float] = []
    for unused_index in range(samples):
        new_sample = [new_values[rng.randrange(len(new_values))] for unused_pick in new_values]
        base_sample = [base_values[rng.randrange(len(base_values))] for unused_pick in base_values]
        diffs.append(median(new_sample) - median(base_sample))
    diffs.sort()
    alpha = 1.0 - CONFIDENCE
    low_index = int(alpha / 2 * samples)
    high_index = min(samples - 1, int((1.0 - alpha / 2) * samples))
    return diffs[low_index], diffs[high_index]


def compare_on_instance(
    instance: str, new_values: list[float], base_values: list[float]
) -> InstanceComparison:
    """Сравнить два алгоритма на одном экземпляре (без поправки Холма)."""
    result = stats.mannwhitneyu(  # pyright: ignore[reportUnknownMemberType]
        new_values, base_values, alternative="less"
    )
    diff_low, diff_high = bootstrap_median_diff(new_values, base_values)
    return InstanceComparison(
        instance=instance,
        p_value=float(result.pvalue),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType, reportAttributeAccessIssue]
        p_holm=float("nan"),
        a12=vargha_delaney_a12(new_values, base_values),
        median_new=median(new_values),
        median_base=median(base_values),
        median_diff=median(new_values) - median(base_values),
        diff_low=diff_low,
        diff_high=diff_high,
    )


def holm_adjust(comparisons: list[InstanceComparison]) -> list[InstanceComparison]:
    """Применить поправку Холма к набору сравнений одного алгоритма."""
    order = sorted(range(len(comparisons)), key=lambda index: comparisons[index].p_value)
    count = len(comparisons)
    adjusted = [0.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * comparisons[index].p_value)
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return [
        InstanceComparison(
            instance=comparison.instance,
            p_value=comparison.p_value,
            p_holm=adjusted[index],
            a12=comparison.a12,
            median_new=comparison.median_new,
            median_base=comparison.median_base,
            median_diff=comparison.median_diff,
            diff_low=comparison.diff_low,
            diff_high=comparison.diff_high,
        )
        for index, comparison in enumerate(comparisons)
    ]


@dataclass(frozen=True)
class AggregateComparison:
    """Сводное сравнение алгоритма с прототипом по всем экземплярам.

    Attributes:
        wilcoxon_p: Односторонний критерий Уилкоксона для связанных выборок
            по медианам на экземплярах.
        median_improvement_percent: Медиана относительного улучшения медиан
            Q_B в процентах (положительное значение — новый лучше).
        significant_instances: Число экземпляров с p_holm < alpha.
        total_instances: Общее число экземпляров.
        mean_a12: Среднее A12 по экземплярам.
    """

    wilcoxon_p: float
    median_improvement_percent: float
    significant_instances: int
    total_instances: int
    mean_a12: float


def aggregate(comparisons: list[InstanceComparison], alpha: float = 0.05) -> AggregateComparison:
    """Свести сравнения по экземплярам в одну строку итоговой таблицы."""
    new_medians = [comparison.median_new for comparison in comparisons]
    base_medians = [comparison.median_base for comparison in comparisons]
    if all(
        new_value == base_value
        for new_value, base_value in zip(new_medians, base_medians, strict=True)
    ):
        wilcoxon_p = 1.0
    else:
        wilcoxon = stats.wilcoxon(  # pyright: ignore[reportUnknownMemberType]
            new_medians, base_medians, alternative="less"
        )
        wilcoxon_p = float(wilcoxon.pvalue)  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue, reportUnknownArgumentType]
    improvements = [
        100.0 * (base_value - new_value) / base_value
        for new_value, base_value in zip(new_medians, base_medians, strict=True)
    ]
    return AggregateComparison(
        wilcoxon_p=wilcoxon_p,
        median_improvement_percent=median(improvements),
        significant_instances=sum(1 for comparison in comparisons if comparison.p_holm < alpha),
        total_instances=len(comparisons),
        mean_a12=sum(comparison.a12 for comparison in comparisons) / len(comparisons),
    )
