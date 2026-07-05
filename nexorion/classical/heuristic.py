"""Greedy heuristic baseline.

Operational satellite schedulers today are dominated by classical heuristics
(greedy insertion, tabu search, simulated annealing).  This module implements a
value-descending greedy insertion strengthened with a hill-climbing local
search, as a *fair* stand-in for "the operator's current production scheduler"
against which the hybrid optimiser's efficiency gain is measured.
"""

from __future__ import annotations

import numpy as np

from ..scheduling.problem import SchedulingProblem


def _feasible_to_add(problem: SchedulingProblem, i: int, chosen: set[int],
                     sat_count: dict[str, int], sat_data: dict[str, float]) -> bool:
    """Whether opportunity ``i`` can be added without breaking any constraint."""
    if problem._adj[i] & chosen:
        return False
    o = problem.opportunities[i]
    cap = problem.sat_data_capacity.get(o.sat_id, np.inf)
    if sat_data.get(o.sat_id, 0.0) + problem.data_volume[i] > cap + 1e-9:
        return False
    pcap = problem.sat_power_capacity.get(o.sat_id, np.inf)
    if sat_count.get(o.sat_id, 0) + 1 > int(np.floor(pcap)):
        return False
    return True


def greedy_schedule(problem: SchedulingProblem) -> np.ndarray:
    """Value-descending greedy insertion respecting conflicts and budgets."""
    order = sorted(range(problem.n), key=lambda i: problem.values[i], reverse=True)
    chosen: set[int] = set()
    sat_count: dict[str, int] = {}
    sat_data: dict[str, float] = {}
    for i in order:
        if _feasible_to_add(problem, i, chosen, sat_count, sat_data):
            chosen.add(i)
            o = problem.opportunities[i]
            sat_count[o.sat_id] = sat_count.get(o.sat_id, 0) + 1
            sat_data[o.sat_id] = sat_data.get(o.sat_id, 0.0) + problem.data_volume[i]
    x = np.zeros(problem.n, dtype=int)
    for i in chosen:
        x[i] = 1
    return x


def _recompute_budgets(problem, chosen):
    sat_count, sat_data = {}, {}
    for i in chosen:
        o = problem.opportunities[i]
        sat_count[o.sat_id] = sat_count.get(o.sat_id, 0) + 1
        sat_data[o.sat_id] = sat_data.get(o.sat_id, 0.0) + problem.data_volume[i]
    return sat_count, sat_data


def local_search(problem: SchedulingProblem, x: np.ndarray, max_passes: int = 4) -> np.ndarray:
    """Hill-climb: 1-add and 1-for-1 swap moves that increase total value."""
    chosen = set(int(i) for i in np.nonzero(x)[0])
    improved = True
    passes = 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        sat_count, sat_data = _recompute_budgets(problem, chosen)

        # (a) Pure additions (fill remaining capacity).
        for i in range(problem.n):
            if i in chosen:
                continue
            if _feasible_to_add(problem, i, chosen, sat_count, sat_data):
                chosen.add(i)
                o = problem.opportunities[i]
                sat_count[o.sat_id] = sat_count.get(o.sat_id, 0) + 1
                sat_data[o.sat_id] = sat_data.get(o.sat_id, 0.0) + problem.data_volume[i]
                improved = True

        # (b) Swap a selected node for a more valuable conflicting one.
        for i in range(problem.n):
            if i in chosen:
                continue
            blockers = problem._adj[i] & chosen
            blocked_value = sum(problem.values[b] for b in blockers)
            if problem.values[i] > blocked_value + 1e-9:
                # Tentatively remove blockers, add i, then refill greedily.
                cand = (chosen - blockers) | {i}
                sc, sd = _recompute_budgets(problem, cand)
                o = problem.opportunities[i]
                if (
                    sd.get(o.sat_id, 0.0) <= problem.sat_data_capacity.get(o.sat_id, np.inf) + 1e-9
                    and sc.get(o.sat_id, 0) <= int(np.floor(problem.sat_power_capacity.get(o.sat_id, np.inf)))
                ):
                    chosen = cand
                    improved = True
    x_new = np.zeros(problem.n, dtype=int)
    for i in chosen:
        x_new[i] = 1
    return x_new


def heuristic_schedule(problem: SchedulingProblem, with_local_search: bool = True) -> np.ndarray:
    """Greedy schedule, optionally refined by local search."""
    x = greedy_schedule(problem)
    if with_local_search:
        x = local_search(problem, x)
    return problem.repair(x)  # guarantee feasibility
