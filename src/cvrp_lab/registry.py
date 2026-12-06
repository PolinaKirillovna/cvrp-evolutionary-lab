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
from cvrp_lab.algorithms.annealing import AnnealingConfig, SimulatedAnnealing
from cvrp_lab.algorithms.base import AccessMode, AnyAlgorithm
from cvrp_lab.algorithms.blackbox_best import LahcConfig, LateAcceptanceHillClimbing
from cvrp_lab.algorithms.eda import EdaConfig, EdaModel, HistogramEda
from cvrp_lab.algorithms.graybox_best import GrayBoxConfig, GuidedGrayBoxSearch
from cvrp_lab.algorithms.nonelitist import CommaSelectionConfig, CommaSelectionEA
from cvrp_lab.algorithms.quality_diversity import MapElites, MapElitesConfig
from cvrp_lab.operators import Insertion, Inversion, MutationOperator, OperatorMix, OrOpt

PROTOTYPE_BLACK_BOX = "one-plus-one-ea"
PROTOTYPE_GRAY_BOX = "greedy-initialized-ea"
GREEDY_REFERENCE = "greedy-nearest-neighbor"

# Значения гиперпараметров зафиксированы по итогам настройки на
# тренировочных экземплярах (results/tuning/winners.json).
LOCAL_INVERSION_CAP = 16


def local_mix(long_weight: float = 0.2) -> MutationOperator:
    """Локальная смесь операторов, победившая в настройке."""
    return OperatorMix(
        operators=(
            Insertion(),
            OrOpt(),
            Inversion(max_length=LOCAL_INVERSION_CAP),
            Inversion(),
        ),
        weights=(1.0, 1.0, 1.0, long_weight),
    )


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
        factory=lambda: CommaSelectionEA(
            CommaSelectionConfig(mu=1, lambda_size=8, operator=local_mix())
        ),
        title="Неэлитический (мю, лямбда)-ЭА",
    ),
    AlgorithmSpec(
        name="annealing",
        section="3.1",
        mode=AccessMode.BLACK_BOX,
        factory=lambda: SimulatedAnnealing(
            AnnealingConfig(initial_acceptance=0.3, end_ratio=1e-2, operator=local_mix())
        ),
        title="Имитация отжига",
    ),
    AlgorithmSpec(
        name="adaptive-ea",
        section="3.2",
        mode=AccessMode.BLACK_BOX,
        factory=lambda: AdaptiveOnePlusOne(
            AdaptiveConfig(initial_theta=1.0, success_factor=1.5, theta_max_fraction=0.1)
        ),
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
        name="eda-edge",
        section="3.3",
        mode=AccessMode.BLACK_BOX,
        factory=lambda: HistogramEda(
            EdaConfig(model=EdaModel.EDGE, population_size=10, segment_cap=60)
        ),
        title="EDA с гистограммой рёбер",
    ),
    AlgorithmSpec(
        name="eda-node",
        section="3.3",
        mode=AccessMode.BLACK_BOX,
        factory=lambda: HistogramEda(
            EdaConfig(model=EdaModel.NODE, population_size=10, segment_cap=30)
        ),
        title="EDA с гистограммой позиций",
    ),
    AlgorithmSpec(
        name="map-elites",
        section="3.4",
        mode=AccessMode.QD,
        factory=lambda: MapElites(MapElitesConfig(initial_solutions=10, operator=local_mix())),
        title="MAP-Elites по числу выездов",
    ),
    AlgorithmSpec(
        name="lahc",
        section="3.5",
        mode=AccessMode.BLACK_BOX,
        factory=lambda: LateAcceptanceHillClimbing(
            LahcConfig(
                history_length=5,
                operator=local_mix(long_weight=0.5),
                restart_patience_factor=10,
            )
        ),
        title="LAHC с локальной смесью операторов",
    ),
    AlgorithmSpec(
        name="guided-graybox",
        section="3.6",
        mode=AccessMode.GRAY_BOX,
        factory=lambda: GuidedGrayBoxSearch(
            GrayBoxConfig(
                neighbors=16,
                history_length=1,
                move_weights=(1.0, 1.0, 1.0),
                restart_patience_factor=None,
            )
        ),
        title="Направленный gray-box поиск",
    ),
)


def spec_by_name(name: str) -> AlgorithmSpec:
    """Найти описание алгоритма по имени."""
    for spec in SPECS:
        if spec.name == name:
            return spec
    raise KeyError(f"Неизвестный алгоритм: {name}")
