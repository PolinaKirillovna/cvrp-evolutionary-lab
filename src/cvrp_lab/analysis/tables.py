"""Таблицы LaTeX для отчёта: медианы Q_B и статистические сравнения."""

from __future__ import annotations

from statistics import median

from cvrp_lab.analysis.stats import AggregateComparison, InstanceComparison

SIGNIFICANCE_LEVEL = 0.05
TINY_P = 1e-4


def format_p(value: float) -> str:
    """p-значение в компактной записи."""
    if value < TINY_P:
        return r"$<10^{-4}$"
    return f"{value:.4f}".replace(".", "{,}")


def format_number(value: float) -> str:
    """Целое с тонкими пробелами между разрядами."""
    return f"{value:,.0f}".replace(",", r"\,")


def format_ratio(value: float) -> str:
    """Отношение с тремя знаками после запятой в русской записи."""
    return f"{value:.3f}".replace(".", "{,}")


def medians_table(
    values: dict[str, dict[str, list[float]]],
    titles: dict[str, str],
    instances: list[str],
    bks: dict[str, float],
    caption: str,
    label: str,
) -> str:
    """Таблица медиан Q_B: строки — экземпляры, столбцы — алгоритмы."""
    algorithms = list(values)
    header = " & ".join(["Экземпляр", "BKS", *[titles[a] for a in algorithms]])
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l" + "r" * (len(algorithms) + 1) + "}",
        r"\hline",
        header + r" \\",
        r"\hline",
    ]
    for instance in instances:
        cells = [instance.replace("X-", ""), format_number(bks[instance])]
        per_instance = [
            median(values[a][instance]) if values[a].get(instance) else float("nan")
            for a in algorithms
        ]
        best = min(per_instance)
        for value in per_instance:
            text = format_number(value)
            if value == best:
                text = rf"\textbf{{{text}}}"
            cells.append(text)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def comparison_table(
    comparisons: list[InstanceComparison],
    caption: str,
    label: str,
) -> str:
    """Таблица сравнения с прототипом по экземплярам: p, A12, разность медиан."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrr}",
        r"\hline",
        r"Экземпляр & Медиана алг. & Медиана прот. & $p_{\text{Холм}}$ & $A_{12}$ & "
        r"$\Delta$ медиан [95\,\% ДИ] \\",
        r"\hline",
    ]
    for comparison in comparisons:
        significant = comparison.p_holm < SIGNIFICANCE_LEVEL
        p_text = format_p(comparison.p_holm)
        if significant:
            p_text = rf"\textbf{{{p_text}}}"
        interval = (
            rf"{format_number(comparison.median_diff)} "
            rf"[{format_number(comparison.diff_low)}; {format_number(comparison.diff_high)}]"
        )
        lines.append(
            " & ".join(
                [
                    comparison.instance.replace("X-", ""),
                    format_number(comparison.median_new),
                    format_number(comparison.median_base),
                    p_text,
                    format_ratio(comparison.a12),
                    interval,
                ]
            )
            + r" \\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def aggregate_table(
    rows: list[tuple[str, str, AggregateComparison]],
    caption: str,
    label: str,
) -> str:
    """Сводная таблица: алгоритм, прототип, Уилкоксон, улучшение, A12."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        r"Алгоритм & Прототип & $p$ Уилкоксона & Медиана улучшения & "
        r"Знач. экз. & Среднее $A_{12}$ \\",
        r"\hline",
    ]
    for title, base_title, summary in rows:
        improvement = f"{summary.median_improvement_percent:+.2f}".replace(".", "{,}") + r"\,\%"
        lines.append(
            " & ".join(
                [
                    title,
                    base_title,
                    format_p(summary.wilcoxon_p),
                    improvement,
                    f"{summary.significant_instances}/{summary.total_instances}",
                    format_ratio(summary.mean_a12),
                ]
            )
            + r" \\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)
