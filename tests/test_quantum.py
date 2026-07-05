"""QAOA and warm-start tests."""

from __future__ import annotations

import itertools

import numpy as np

from nexorion.config import QAOAConfig
from nexorion.model import Constellation
from nexorion.scheduling.problem import SchedulingProblem
from nexorion.scheduling.qubo import build_qubo
from nexorion.quantum.qaoa import solve_qaoa_component, qaoa_available
from nexorion.quantum.warmstart import build_warm_start
from tests.conftest import make_satellite, toy_opportunity


def _triangle_problem():
    # Three mutually-conflicting obs (a clique) with values 3, 2, 2 -> MWIS picks
    # the single value-3 node.  Same satellite, overlapping in time.
    sat = make_satellite("SAT-A", slew_rate_deg_s=0.1)
    opps = [
        toy_opportunity(0, "SAT-A", "R0", 0.0, dur_s=30.0, value=3.0, pointing=(1, 0, 0)),
        toy_opportunity(1, "SAT-A", "R1", 1.0, dur_s=30.0, value=2.0, pointing=(0, 1, 0)),
        toy_opportunity(2, "SAT-A", "R2", 2.0, dur_s=30.0, value=2.0, pointing=(0, 0, 1)),
    ]
    return SchedulingProblem(opps, Constellation([sat]))


def test_qaoa_solves_small_mwis_to_optimum():
    if not qaoa_available():
        return
    prob = _triangle_problem()
    assert len(prob.conflicts) == 3            # it really is a triangle
    q = build_qubo(prob)
    res = solve_qaoa_component(q, QAOAConfig(reps=2, maxiter=120, restarts=3))
    bits = np.array([res.bitstring[g] for g in q.var_index])
    # Brute-force optimum for comparison.
    best = min(itertools.product([0, 1], repeat=q.n), key=lambda b: q.energy(np.array(b)))
    assert q.energy(bits) <= q.energy(np.array(best)) + 1e-6
    assert bits.sum() == 1                      # exactly one node selected
    assert bits[0] == 1                         # the most valuable one


def test_warm_start_is_feasible_and_covers_all_vars():
    prob = _triangle_problem()
    ws = build_warm_start(prob, QAOAConfig(reps=1, maxiter=60), use_quantum=True, timeout_s=30)
    assert ws.assignment.shape == (prob.n,)
    assert prob.evaluate(ws.assignment).feasible


def test_warm_start_classical_path_runs_without_quantum():
    prob = _triangle_problem()
    ws = build_warm_start(prob, QAOAConfig(), use_quantum=False)
    assert not ws.quantum_used
    assert prob.evaluate(ws.assignment).feasible
