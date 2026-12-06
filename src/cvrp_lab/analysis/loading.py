"""Чтение сырых результатов экспериментов для анализа."""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunRecord:
    """Одна строка runs.csv."""

    algorithm: str
    instance: str
    n: int
    seed: int
    q_b: float
    elapsed_seconds: float


@dataclass(frozen=True)
class CurveRecord:
    """Кривая лучшего значения одного запуска и дополнительные следы."""

    instance: str
    seed: int
    curve: list[tuple[int, float]]
    extras: dict[str, Any]


def load_runs(runs_path: Path) -> list[RunRecord]:
    """Прочитать все строки runs.csv."""
    with runs_path.open(newline="", encoding="utf-8") as stream:
        return [
            RunRecord(
                algorithm=row["algorithm"],
                instance=row["instance"],
                n=int(row["n"]),
                seed=int(row["seed"]),
                q_b=float(row["q_b"]),
                elapsed_seconds=float(row["elapsed_seconds"]),
            )
            for row in csv.DictReader(stream)
        ]


def q_values(records: list[RunRecord], algorithm: str, instance: str) -> list[float]:
    """Значения Q_B алгоритма на экземпляре, упорядоченные по seed."""
    rows = [
        record
        for record in records
        if record.algorithm == algorithm and record.instance == instance
    ]
    rows.sort(key=lambda record: record.seed)
    return [record.q_b for record in rows]


def load_curves(curves_dir: Path, algorithm: str) -> list[CurveRecord]:
    """Прочитать все кривые алгоритма из jsonl.gz."""
    path = curves_dir / f"{algorithm}.jsonl.gz"
    records: list[CurveRecord] = []
    seen: set[tuple[str, int]] = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            payload = json.loads(line)
            key = (payload["instance"], payload["seed"])
            record = CurveRecord(
                instance=payload["instance"],
                seed=payload["seed"],
                curve=[(int(point[0]), float(point[1])) for point in payload["curve"]],
                extras=payload.get("extras", {}),
            )
            if key in seen:
                records = [
                    existing for existing in records if (existing.instance, existing.seed) != key
                ]
            seen.add(key)
            records.append(record)
    return records


def curve_on_grid(curve: list[tuple[int, float]], grid: list[int]) -> list[float]:
    """Значения лучшей стоимости на общей сетке номеров оценок."""
    values: list[float] = []
    position = 0
    best = float("inf")
    for point in grid:
        while position < len(curve) and curve[position][0] <= point:
            best = curve[position][1]
            position += 1
        values.append(best)
    return values
