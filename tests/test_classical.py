"""Classical MILP and heuristic tests."""

from __future__ import annotations

import itertools

import numpy as np

from nexorion.model import Constellation
from nexorion.scheduling.problem import SchedulingProblem
from nexorion.classical.milp import solve_milp
from nexorion.classical.heuristic import heuristic_schedule
from tests.conftest import make_satellite, toy_opportunity


def _problem(seed):
    rng = np.random.default_rng(seed)
    sats = [make_satellite(f"S{k}", slew_rate_deg_s=0.5) for k in range(3)]
    opps = []
    oid = 0
    for s in range(3):
        t = 0.0
        for _ in range(5):
            opps.append(toy_opportunity(oid, f"S{s}", f"R{oid}", t,
                                        dur_s=20.0, value=float(rng.integers(1, 6)),
                                        pointing=tuple(rng.normal(size=3))))
            t += rng.uniform(5, 60)
            oid += 1
    return SchedulingProblem(opps, Constellation(sats))


def _brute_force_value(prob):
    best = -1.0
    for bits in itertools.product([0, 1], repeat=prob.n):
        ev = prob.evaluate(np.array(bits))
        if ev.feasible and ev.total_value > best:
            best = ev.total_value
    return best


def test_milp_matches_brute_force():
    prob = _problem(seed=3)
    assert prob.n <= 16                          # keep brute force cheap
    r = solve_milp(prob, time_limit_s=10)
    assert r.optimal
    assert abs(r.value - _brute_force_value(prob)) < 1e-6


def test_milp_warm_start_matches_cold():
    prob = _problem(seed=5)
    cold = solve_milp(prob, warm_start=None, time_limit_s=10)
    warm = solve_milp(prob, warm_start=prob.repair(np.ones(prob.n)), time_limit_s=10)
    assert abs(cold.value - warm.value) < 1e-6   # warm start must not change the optimum


def test_warm_start_acts_as_a_floor():
    # A warm-started solve must never return a worse objective than the (feasible)
    # warm start itself - the warm start is a valid incumbent.  CBC does not
    # reliably honour PuLP MIP starts, so solve_milp enforces this floor.
    prob = _problem(seed=11)
    ws = prob.repair(np.ones(prob.n))           # a feasible warm start
    ws_value = prob.evaluate(ws).total_value
    r = solve_milp(prob, warm_start=ws, time_limit_s=10)
    assert r.value >= ws_value - 1e-6


def test_heuristic_is_feasible_and_no_better_than_optimal():
    prob = _problem(seed=7)
    x = heuristic_schedule(prob)
    ev = prob.evaluate(x)
    assert ev.feasible
    opt = solve_milp(prob, time_limit_s=10).value
    assert ev.total_value <= opt + 1e-6
