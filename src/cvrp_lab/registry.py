"""Реестр алгоритмов: имя, раздел задания, режим доступа и фабрика.

Реестр связывает эксперименты и отчёт с кодом: запуски настраиваются по
именам, а колонки таблиц ссылаются на разделы задания. Прототипы курса
включены в реестр отдельными записями, чтобы проходить через общий код
экспериментов.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from cvrp_lab.algorithms.adaptive import AdaptiveConfig, AdaptiveOnePlusOne
from cvrp_lab.algorithms.annealing import SimulatedAnnealing
from cvrp_lab.algorithms.base import AccessMode, AnyAlgorithm
from cvrp_lab.algorithms.blackbox_best import LateAcceptanceHillClimbing
from cvrp_lab.algorithms.eda import EdaConfig, EdaModel, HistogramEda
from cvrp_lab.algorithms.graybox_best import GuidedGrayBoxSearch
from cvrp_lab.algorithms.nonelitist import CommaSelectionEA
from cvrp_lab.algorithms.quality_diversity import MapElites

PROTOTYPE_BLACK_BOX = "one-plus-one-ea"
PROTOTYPE_GRAY_BOX = "greedy-initialized-ea"
GREEDY_REFERENCE = "greedy-nearest-neighbor"


@dataclass(frozen=True)
class AlgorithmSpec:
    """Описание алгоритма в реестре.

    Attributes:
        name: Короткое имя для конфигураций и файлов результатов.
        section: Раздел задания, к которому относится алгоритм.
        mode: Режим доступа к данным задачи.
        factory: Фабрика свежего экземпляра алгоритма (None для прототипов).
        title: Название для таблиц и подписей отчёта.
    """

    name: str
    section: str
    mode: AccessMode
    factory: Callable[[], AnyAlgorithm] | None
    title: str


SPECS: tuple[AlgorithmSpec, ...] = (
    AlgorithmSpec(
        name=PROTOTYPE_BLACK_BOX,
        section="2.4",
        mode=AccessMode.BLACK_BOX,
        factory=None,
        title="Прототип OnePlusOneEA",
    ),
    AlgorithmSpec(
        name=PROTOTYPE_GRAY_BOX,
        section="2.4",
        mode=AccessMode.GRAY_BOX,
        factory=None,
        title="Прототип GreedyInitializedEA",
    ),
    AlgorithmSpec(
        name=GREEDY_REFERENCE,
        section="2.4",
        mode=AccessMode.GRAY_BOX,
        factory=None,
        title="Жадная перестановка",
    ),
    AlgorithmSpec(
        name="comma-ea",
        section="3.1",
        mode=AccessMode.BLACK_BOX,
        factory=CommaSelectionEA,
        title="Неэлитический (мю, лямбда)-ЭА",
    ),
    AlgorithmSpec(
        name="annealing",
        section="3.1",
        mode=AccessMode.BLACK_BOX,
        factory=SimulatedAnnealing,
        title="Имитация отжига",
    ),
    AlgorithmSpec(
        name="adaptive-ea",
        section="3.2",
        mode=AccessMode.BLACK_BOX,
        factory=AdaptiveOnePlusOne,
        title="Адаптивный (1+1)-ЭА",
    ),
    AlgorithmSpec(
        name="fixed-theta-1",
        section="3.2",
        mode=AccessMode.BLACK_BOX,
        factory=lambda: AdaptiveOnePlusOne(AdaptiveConfig(initial_theta=1.0, adapt=False)),
        title="(1+1)-ЭА с фиксированным шагом, тета = 1",
    ),
    AlgorithmSpec(
        name="fixed-theta-best",
        section="3.2",
        mode=AccessMode.BLACK_BOX,
        factory=lambda: AdaptiveOnePlusOne(AdaptiveConfig(initial_theta=2.0, adapt=False)),
        title="(1+1)-ЭА с лучшим фиксированным шагом",
    ),
    AlgorithmSpec(
        name="eda-edge",
        section="3.3",
        mode=AccessMode.BLACK_BOX,
        factory=lambda: HistogramEda(EdaConfig(model=EdaModel.EDGE)),
        title="EDA с гистограммой рёбер",
    ),
    AlgorithmSpec(
        name="eda-node",
        section="3.3",
        mode=AccessMode.BLACK_BOX,
        factory=lambda: HistogramEda(EdaConfig(model=EdaModel.NODE)),
        title="EDA с гистограммой позиций",
    ),
    AlgorithmSpec(
        name="map-elites",
        section="3.4",
        mode=AccessMode.QD,
        factory=MapElites,
        title="MAP-Elites по числу выездов",
    ),
    AlgorithmSpec(
        name="lahc",
        section="3.5",
        mode=AccessMode.BLACK_BOX,
        factory=LateAcceptanceHillClimbing,
        title="LAHC с локальной смесью операторов",
    ),
    AlgorithmSpec(
        name="guided-graybox",
        section="3.6",
        mode=AccessMode.GRAY_BOX,
        factory=GuidedGrayBoxSearch,
        title="Направленный gray-box поиск",
    ),
)


def spec_by_name(name: str) -> AlgorithmSpec:
    """Найти описание алгоритма по имени."""
    for spec in SPECS:
        if spec.name == name:
            return spec
    raise KeyError(f"Неизвестный алгоритм: {name}")
