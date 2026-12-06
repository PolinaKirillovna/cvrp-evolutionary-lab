"""Раздел 3.6: алгоритм для режима gray-box против GreedyInitializedEA.

Три источника преимущества над прототипом:

* **Начальное решение по сбережениям Кларка — Райта**: маршруты сливаются
  в порядке убывания сбережений s(i, j) = d(0, i) + d(0, j) - d(i, j) с
  учётом вместимости; полученные маршруты сцепляются в гигантский тур по
  близости концов. Такое решение заметно лучше жадного ближайшего соседа.
* **Направленные мутации по спискам ближайших соседей**: 2-opt-ход,
  or-opt-перенос и обмен применяются не к случайным позициям, а к парам
  «клиент — его близкий сосед», поэтому доля улучшающих ходов существенно
  выше, чем у слепых мутаций.
* **Перезапуск из возмущённого лучшего решения** вместо случайной
  перестановки: при бюджете 100n случайный рестарт почти никогда не
  успевает вернуться к достигнутому уровню.

Принятие решений — по правилу запоздалого принятия (не хуже текущего или
не хуже уровня L шагов назад). Все кандидаты оцениваются через бюджет;
расстояния используются только для выбора кандидатов.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cvrp_lab.access import GrayBoxView
from cvrp_lab.algorithms.base import GrayBoxAlgorithm
from cvrp_lab.course import BudgetExhausted

DEFAULT_NEIGHBORS = 12
DEFAULT_HISTORY_MINIMUM = 50
DEFAULT_PERTURBATION_STRENGTH = 4
DEFAULT_RESTART_PATIENCE_FACTOR = 10
TWO_OPT_WEIGHT = 1.0
OR_OPT_WEIGHT = 1.0
SWAP_WEIGHT = 0.5
MAX_BLOCK = 3
MINIMUM_BRIDGE_SIZE = 4

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GrayBoxConfig:
    """Параметры gray-box алгоритма.

    Attributes:
        neighbors: Число ближайших соседей в списках кандидатов.
        history_length: Длина истории принятия L; ``None`` — max(50, n).
        restart_patience_factor: Множитель n в пороге перезапуска от лучшего
            решения; ``None`` отключает перезапуски.
        perturbation_strength: Число двойных мостов при перезапуске.
        move_weights: Веса ходов (2-opt, or-opt, обмен).
    """

    neighbors: int = DEFAULT_NEIGHBORS
    history_length: int | None = None
    restart_patience_factor: int | None = DEFAULT_RESTART_PATIENCE_FACTOR
    perturbation_strength: int = DEFAULT_PERTURBATION_STRENGTH
    move_weights: tuple[float, float, float] = (TWO_OPT_WEIGHT, OR_OPT_WEIGHT, SWAP_WEIGHT)

    def __post_init__(self) -> None:
        """Проверить области допустимых значений параметров."""
        if self.neighbors < 1:
            raise ValueError("neighbors должен быть положительным")
        if self.perturbation_strength < 1:
            raise ValueError("perturbation_strength должен быть положительным")
        if any(weight < 0 for weight in self.move_weights) or sum(self.move_weights) <= 0:
            raise ValueError("Веса ходов должны быть неотрицательны и не все нулевые")


def clarke_wright_routes(view: GrayBoxView) -> list[list[int]]:
    """Построить маршруты методом сбережений Кларка — Райта."""
    n = view.n
    dist = np.asarray(view.dist, dtype=np.float64)
    depot = np.asarray(view.depot_dist, dtype=np.float64)
    demand = list(view.node_q)
    savings = depot[:, None] + depot[None, :] - dist
    upper = np.triu_indices(n, k=1)
    order = np.argsort(savings[upper])[::-1]
    pair_left = upper[0][order]
    pair_right = upper[1][order]

    route_of: list[int] = list(range(n))
    routes: dict[int, list[int]] = {index: [index] for index in range(n)}
    loads: dict[int, float] = {index: demand[index] for index in range(n)}
    capacity = view.capacity

    pairs: list[tuple[int, int]] = list(zip(pair_left.tolist(), pair_right.tolist(), strict=False))
    for left, right in pairs:
        route_a, route_b = route_of[left], route_of[right]
        if route_a == route_b or loads[route_a] + loads[route_b] > capacity:
            continue
        nodes_a, nodes_b = routes[route_a], routes[route_b]
        # Слияние допустимо, только если оба клиента на концах своих маршрутов.
        if nodes_a[-1] == left and nodes_b[0] == right:
            merged = nodes_a + nodes_b
        elif nodes_b[-1] == right and nodes_a[0] == left:
            merged = nodes_b + nodes_a
        elif nodes_a[0] == left and nodes_b[0] == right:
            merged = list(reversed(nodes_a)) + nodes_b
        elif nodes_a[-1] == left and nodes_b[-1] == right:
            merged = nodes_a + list(reversed(nodes_b))
        else:
            continue
        del routes[route_b]
        routes[route_a] = merged
        loads[route_a] += loads[route_b]
        del loads[route_b]
        for node in merged:
            route_of[node] = route_a
    return list(routes.values())


def chain_routes(routes: list[list[int]], dist: FloatArray) -> list[int]:
    """Сцепить маршруты в гигантский тур по близости их концов."""
    remaining = routes.copy()
    chained = remaining.pop(0)
    tour = list(chained)
    while remaining:
        tail = tour[-1]
        best_index = 0
        best_distance = float("inf")
        best_reversed = False
        for index, route in enumerate(remaining):
            head_distance = float(dist[tail, route[0]])
            tail_distance = float(dist[tail, route[-1]])
            if head_distance < best_distance:
                best_index, best_distance, best_reversed = index, head_distance, False
            if tail_distance < best_distance:
                best_index, best_distance, best_reversed = index, tail_distance, True
        route = remaining.pop(best_index)
        tour.extend(reversed(route) if best_reversed else route)
    return tour


class GuidedGrayBoxSearch(GrayBoxAlgorithm):
    """Поиск с начальным решением Кларка — Райта и направленными мутациями."""

    def __init__(self, config: GrayBoxConfig | None = None) -> None:
        """Создать алгоритм с конфигурацией по умолчанию или заданной."""
        self.config = config if config is not None else GrayBoxConfig()

    def build_neighbor_lists(self, view: GrayBoxView) -> IntArray:
        """Списки ближайших соседей каждого клиента по матрице расстояний."""
        dist = np.asarray(view.dist, dtype=np.float64)
        np.fill_diagonal(dist, np.inf)
        count = min(self.config.neighbors, view.n - 1)
        return np.argsort(dist, axis=1)[:, :count].astype(np.int64)

    def guided_candidate(
        self,
        current: list[int],
        positions: list[int],
        neighbor_lists: IntArray,
        rng: random.Random,
    ) -> list[int]:
        """Построить кандидата направленным ходом вокруг пары близких клиентов."""
        n = len(current)
        anchor_position = rng.randrange(n)
        anchor = current[anchor_position]
        neighbor_row = neighbor_lists[anchor]
        neighbor = int(neighbor_row[rng.randrange(len(neighbor_row))])
        neighbor_position = positions[neighbor]
        if neighbor_position == anchor_position:
            return current.copy()
        left, right = sorted((anchor_position, neighbor_position))
        child = current.copy()
        move = rng.choices((0, 1, 2), weights=self.config.move_weights, k=1)[0]
        if move == 0:
            # 2-opt: развернуть отрезок так, чтобы anchor и neighbor стали соседями.
            child[left + 1 : right + 1] = reversed(child[left + 1 : right + 1])
        elif move == 1:
            # or-opt: перенести блок с anchor вплотную к neighbor.
            block_length = min(rng.randint(1, MAX_BLOCK), n - 1)
            start = min(anchor_position, n - block_length)
            if start <= neighbor_position < start + block_length:
                # Сосед попал в переносимый блок: ход вырождается, делаем 2-opt.
                child[left + 1 : right + 1] = reversed(child[left + 1 : right + 1])
                return child
            block = child[start : start + block_length]
            del child[start : start + block_length]
            insert_after = child.index(neighbor)
            child[insert_after + 1 : insert_after + 1] = block
        else:
            child[left], child[right] = child[right], child[left]
        return child

    def double_bridge(self, permutation: list[int], rng: random.Random) -> list[int]:
        """Классическое возмущение «двойной мост» на гигантском туре."""
        n = len(permutation)
        if n < MINIMUM_BRIDGE_SIZE:
            return permutation.copy()
        cuts = sorted(rng.sample(range(1, n), 3))
        first, second, third = cuts
        return (
            permutation[:first]
            + permutation[second:third]
            + permutation[first:second]
            + permutation[third:]
        )

    def search(self, view: GrayBoxView, rng: random.Random) -> None:
        """Запустить направленный поиск до исчерпания бюджета."""
        config = self.config
        n = view.n
        history_length = (
            config.history_length
            if config.history_length is not None
            else max(DEFAULT_HISTORY_MINIMUM, n)
        )
        patience = (
            None
            if config.restart_patience_factor is None
            else max(100, config.restart_patience_factor * n)
        )
        neighbor_lists = self.build_neighbor_lists(view)
        dist = np.asarray(view.dist, dtype=np.float64)

        current = chain_routes(clarke_wright_routes(view), dist)
        try:
            current_cost = view.evaluate(current)
            positions = [0] * n
            for position, node in enumerate(current):
                positions[node] = position
            best, best_cost = current, current_cost
            history = [current_cost] * history_length
            step = 0
            since_best = 0
            while True:
                if patience is not None and since_best >= patience:
                    candidate = best
                    for unused_jump in range(config.perturbation_strength):
                        candidate = self.double_bridge(candidate, rng)
                    current = candidate
                    current_cost = view.evaluate(current)
                    for position, node in enumerate(current):
                        positions[node] = position
                    history = [max(current_cost, best_cost)] * history_length
                    since_best = 0
                    continue
                candidate = self.guided_candidate(current, positions, neighbor_lists, rng)
                candidate_cost = view.evaluate(candidate)
                slot = step % history_length
                if candidate_cost <= current_cost or candidate_cost <= history[slot]:
                    current, current_cost = candidate, candidate_cost
                    for position, node in enumerate(current):
                        positions[node] = position
                history[slot] = min(history[slot], current_cost)
                if current_cost < best_cost:
                    best, best_cost = current, current_cost
                    since_best = 0
                else:
                    since_best += 1
                step += 1
        except BudgetExhausted:
            return
