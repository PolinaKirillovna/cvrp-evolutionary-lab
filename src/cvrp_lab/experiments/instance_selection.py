"""Стратифицированный случайный выбор тестовых и тренировочных экземпляров.

Выбор выполняется один раз, до любой настройки гиперпараметров, с
фиксированным seed. Сто экземпляров сортируются по числу клиентов и
делятся на пять групп по двадцать; из каждой группы случайно берутся два
тестовых и два тренировочных экземпляра. Так в обоих наборах оказываются
экземпляры разных размеров, а сами наборы не пересекаются.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from cvrp_lab.course import available_instances

SELECTION_SEED = 20262027
STRATA_COUNT = 5
TEST_PER_STRATUM = 2
TRAINING_PER_STRATUM = 2
INSTANCE_NAME_PATTERN = re.compile(r"^X-n(\d+)-k\d+$")


class InstanceNameError(ValueError):
    """Имя экземпляра не соответствует шаблону набора X."""


def customers_in(name: str) -> int:
    """Число клиентов экземпляра по его имени: в X-n указана величина n + 1."""
    match = INSTANCE_NAME_PATTERN.match(name)
    if match is None:
        raise InstanceNameError(f"Неожиданное имя экземпляра: {name}")
    return int(match.group(1)) - 1


@dataclass(frozen=True)
class InstanceSplit:
    """Итог выбора: тестовые и тренировочные экземпляры с размерами."""

    selection_seed: int
    strata: list[list[str]]
    test: list[str]
    training: list[str]

    def as_json(self) -> str:
        """Представление для configs/instances.json."""
        payload = {
            "selection_seed": self.selection_seed,
            "strata_count": len(self.strata),
            "test": {name: customers_in(name) for name in self.test},
            "training": {name: customers_in(name) for name in self.training},
        }
        return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def select_instances(seed: int = SELECTION_SEED) -> InstanceSplit:
    """Выбрать тестовые и тренировочные экземпляры стратифицированно."""
    names = sorted(available_instances(), key=lambda name: (customers_in(name), name))
    if len(names) % STRATA_COUNT:
        raise InstanceNameError("Число экземпляров должно делиться на число групп")
    stratum_size = len(names) // STRATA_COUNT
    strata = [
        names[index * stratum_size : (index + 1) * stratum_size] for index in range(STRATA_COUNT)
    ]
    rng = random.Random(seed)
    test: list[str] = []
    training: list[str] = []
    for stratum in strata:
        chosen = rng.sample(stratum, TEST_PER_STRATUM + TRAINING_PER_STRATUM)
        test.extend(chosen[:TEST_PER_STRATUM])
        training.extend(chosen[TEST_PER_STRATUM:])
    return InstanceSplit(selection_seed=seed, strata=strata, test=test, training=training)


def write_instances_config(path: Path, seed: int = SELECTION_SEED) -> InstanceSplit:
    """Выбрать экземпляры и записать configs/instances.json."""
    split = select_instances(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(split.as_json(), encoding="utf-8")
    return split
