"""Heuristic and uninformed graph search algorithms for ambulance routing."""

from __future__ import annotations

import heapq
import math
import time
from enum import Enum
from typing import Dict, List, Tuple

from agent.environment import CityEnvironment
from agent.models import RouteResult


class SearchAlgorithm(str, Enum):
    """Supported graph search algorithms for pathfinding."""

    ASTAR = "A* Search"
    DIJKSTRA = "Dijkstra (UCS)"
    GREEDY = "Greedy Best-First"


def _heuristic_time_min(env: CityEnvironment, node_id: str, goal_id: str) -> float:
    """
    Admissible and consistent travel-time heuristic:
    h(n) = (EuclideanDistance(n, goal) / max_speed_kmh) * 60.

    Since road distances are >= Euclidean distance and effective speed <= max_speed_kmh,
    h(n) never overestimates the true minimum travel time.
    """
    n1 = env.nodes[node_id]
    n2 = env.nodes[goal_id]
    straight_km = math.hypot(n1.x - n2.x, n1.y - n2.y)
    return (straight_km / env.max_speed_kmh) * 60.0


def find_route(
    env: CityEnvironment,
    start_id: str,
    goal_id: str,
    algorithm: SearchAlgorithm = SearchAlgorithm.ASTAR,
) -> RouteResult:
    """Compute a route from `start_id` to `goal_id` using the selected search algorithm."""
    t0 = time.perf_counter()

    if start_id not in env.nodes or goal_id not in env.nodes:
        return RouteResult(algorithm.value, [], float("inf"), 0.0, 0, 0.0, False)

    if start_id == goal_id:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RouteResult(algorithm.value, [start_id], 0.0, 0.0, 1, round(elapsed_ms, 4), True)

    # Priority queue entries: (priority, counter, current_node)
    counter = 0
    h0 = _heuristic_time_min(env, start_id, goal_id)
    start_priority = 0.0 if algorithm == SearchAlgorithm.DIJKSTRA else h0
    frontier: List[Tuple[float, int, str]] = [(start_priority, counter, start_id)]

    came_from: Dict[str, str] = {}
    g_cost: Dict[str, float] = {start_id: 0.0}
    closed: set[str] = set()
    nodes_expanded = 0

    while frontier:
        _, _, current = heapq.heappop(frontier)
        if current in closed:
            continue
        closed.add(current)
        nodes_expanded += 1

        if current == goal_id:
            path = _reconstruct_path(came_from, start_id, goal_id)
            total_time, total_dist = _measure_path(env, path)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RouteResult(
                algorithm=algorithm.value,
                path=path,
                total_time_min=round(total_time, 2),
                total_distance_km=round(total_dist, 2),
                nodes_expanded=nodes_expanded,
                computation_ms=round(elapsed_ms, 4),
                found=True,
            )

        for neighbor, edge in env.adjacency[current].items():
            if edge.is_blocked or neighbor in closed:
                continue

            tentative_g = g_cost[current] + edge.travel_time_min
            if tentative_g < g_cost.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_cost[neighbor] = tentative_g
                h_val = _heuristic_time_min(env, neighbor, goal_id)
                if algorithm == SearchAlgorithm.ASTAR:
                    priority = tentative_g + h_val
                elif algorithm == SearchAlgorithm.DIJKSTRA:
                    priority = tentative_g
                else:  # GREEDY
                    priority = h_val
                counter += 1
                heapq.heappush(frontier, (priority, counter, neighbor))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return RouteResult(
        algorithm=algorithm.value,
        path=[],
        total_time_min=float("inf"),
        total_distance_km=0.0,
        nodes_expanded=nodes_expanded,
        computation_ms=round(elapsed_ms, 4),
        found=False,
    )


def compare_algorithms(
    env: CityEnvironment, start_id: str, goal_id: str
) -> List[RouteResult]:
    """Run A*, Dijkstra, and Greedy Best-First Search on the same query for benchmarking."""
    return [
        find_route(env, start_id, goal_id, SearchAlgorithm.ASTAR),
        find_route(env, start_id, goal_id, SearchAlgorithm.DIJKSTRA),
        find_route(env, start_id, goal_id, SearchAlgorithm.GREEDY),
    ]


def _reconstruct_path(came_from: Dict[str, str], start_id: str, goal_id: str) -> List[str]:
    path = [goal_id]
    curr = goal_id
    while curr != start_id:
        curr = came_from[curr]
        path.append(curr)
    path.reverse()
    return path


def _measure_path(env: CityEnvironment, path: List[str]) -> Tuple[float, float]:
    total_time = 0.0
    total_dist = 0.0
    for i in range(len(path) - 1):
        edge = env.get_edge(path[i], path[i + 1])
        if edge is None:
            return float("inf"), 0.0
        total_time += edge.travel_time_min
        total_dist += edge.distance_km
    return total_time, total_dist
