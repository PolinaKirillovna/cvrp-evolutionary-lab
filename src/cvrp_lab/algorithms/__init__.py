"""Алгоритмы лабораторной работы по разделам задания."""

from __future__ import annotations

from cvrp_lab.algorithms.adaptive import AdaptiveConfig, AdaptiveOnePlusOne
from cvrp_lab.algorithms.annealing import AnnealingConfig, SimulatedAnnealing
from cvrp_lab.algorithms.base import (
    AccessMode,
    AnyAlgorithm,
    BlackBoxAlgorithm,
    GrayBoxAlgorithm,
    QDAlgorithm,
    SearchAlgorithm,
    ViewOptimizer,
    run_algorithm,
)
from cvrp_lab.algorithms.blackbox_best import LahcConfig, LateAcceptanceHillClimbing
from cvrp_lab.algorithms.eda import EdaConfig, EdaModel, HistogramEda
from cvrp_lab.algorithms.graybox_best import GrayBoxConfig, GuidedGrayBoxSearch
from cvrp_lab.algorithms.nonelitist import CommaSelectionConfig, CommaSelectionEA
from cvrp_lab.algorithms.quality_diversity import MapElites, MapElitesConfig

__all__ = [
    "AccessMode",
    "AdaptiveConfig",
    "AdaptiveOnePlusOne",
    "AnnealingConfig",
    "AnyAlgorithm",
    "BlackBoxAlgorithm",
    "CommaSelectionConfig",
    "CommaSelectionEA",
    "EdaConfig",
    "EdaModel",
    "GrayBoxAlgorithm",
    "GrayBoxConfig",
    "GuidedGrayBoxSearch",
    "HistogramEda",
    "LahcConfig",
    "LateAcceptanceHillClimbing",
    "MapElites",
    "MapElitesConfig",
    "QDAlgorithm",
    "SearchAlgorithm",
    "SimulatedAnnealing",
    "ViewOptimizer",
    "run_algorithm",
]
