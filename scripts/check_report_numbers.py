#!/usr/bin/env python3
"""Сверка чисел, продублированных в тексте отчёта, с данными анализа.

Числа в таблицах отчёта генерируются скриптами напрямую; этот скрипт
проверяет те числа, которые дополнительно упомянуты в тексте разделов.
Каждая запись таблицы ожиданий: ключ сравнения в aggregates.json, поле
и формат, в котором число должно встретиться в report.tex.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT = REPO_ROOT / "report" / "report.tex"
AGGREGATES = REPO_ROOT / "results" / "processed" / "aggregates.json"


def russian_percent(value: float) -> str:
    """Процент с двумя знаками в русской записи: +5{,}60."""
    return f"{value:+.2f}".replace(".", "{,}")


def russian_ratio(value: float) -> str:
    """Доля с двумя знаками в русской записи: 0{,}97."""
    return f"{value:.2f}".replace(".", "{,}")


def expectations(aggregates: dict[str, dict[str, float]]) -> list[tuple[str, str]]:
    """Пары (описание, подстрока, которая обязана встретиться в отчёте)."""
    pairs: list[tuple[str, str]] = []

    def add(comparison: str, label: str) -> None:
        data = aggregates[comparison]
        pairs.append(
            (
                f"{label}: медиана улучшения",
                russian_percent(data["median_improvement_percent"]) + r"\,\%",
            )
        )
        pairs.append(
            (
                f"{label}: среднее A12",
                russian_ratio(data["mean_a12"]),
            )
        )

    add("adaptive-ea-vs-bb", "адаптивный против прототипа")
    add("fixed-theta-1-vs-bb", "тета=1 против прототипа")
    add("lahc-vs-bb", "LAHC против прототипа")
    add("guided-graybox-vs-gb", "gray-box против прототипа")
    return pairs


def main() -> int:
    """Проверить вхождение ожидаемых чисел в отчёт."""
    if not AGGREGATES.is_file():
        print("Нет results/processed/aggregates.json: сначала выполните analyze")
        return 1
    aggregates = json.loads(AGGREGATES.read_text(encoding="utf-8"))
    text = REPORT.read_text(encoding="utf-8")
    missing = [(label, token) for label, token in expectations(aggregates) if token not in text]
    for label, token in missing:
        print(f"НЕ НАЙДЕНО: {label}: ожидается «{token}»")
    if "TBD" in text:
        print("В отчёте остались метки TBD")
        return 1
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
