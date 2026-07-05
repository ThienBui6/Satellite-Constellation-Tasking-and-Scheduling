"""Scheduling-problem and QUBO tests."""

from __future__ import annotations

import itertools

import numpy as np
from qiskit.quantum_info import Statevector

from nexorion.model import Constellation
from nexorion.scheduling.problem import SchedulingProblem
from nexorion.scheduling.qubo import build_qubo, qubo_to_ising
from tests.conftest import make_satellite, toy_opportunity


def _toy_problem():
    # Two satellites; on SAT-A three near-simultaneous obs (mutually slew-conflicting),
    # plus two obs of the same request REQ-X on different sats (request-unique).
    sat_a = make_satellite("SAT-A", slew_rate_deg_s=1.0)
    sat_b = make_satellite("SAT-B", slew_rate_deg_s=1.0)
    opps = [
        toy_opportunity(0, "SAT-A", "R0", 0.0, value=3.0, pointing=(1, 0, 0)),
        toy_opportunity(1, "SAT-A", "R1", 5.0, value=2.0, pointing=(0, 1, 0)),
        toy_opportunity(2, "SAT-A", "R2", 9.0, value=2.0, pointing=(-1, 0, 0)),
        toy_opportunity(3, "SAT-A", "RX", 400.0, value=1.0, pointing=(1, 0, 0)),
        toy_opportunity(4, "SAT-B", "RX", 405.0, value=1.0, pointing=(1, 0, 0)),
    ]
    return SchedulingProblem(opps, Constellation([sat_a, sat_b]))


def test_temporal_overlap_creates_conflict():
    prob = _toy_problem()
    # Obs 0 (t=0..10) and obs 1 (t=5..15) overlap on SAT-A -> conflict edge.
    assert (0, 1) in prob.conflicts


def test_same_request_is_unique():
    prob = _toy_problem()
    # Obs 3 and 4 both serve request RX -> conflict (image target at most once).
    assert (3, 4) in prob.conflicts


def test_repair_yields_feasible_assignment():
    prob = _toy_problem()
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.integers(0, 2, size=prob.n)
        rep = prob.repair(x)
        assert prob.evaluate(rep).feasible


def test_qubo_ising_equivalence_exact():
    prob = _toy_problem()
    q = build_qubo(prob)
    op, offset = qubo_to_ising(q)
    rng = np.random.default_rng(1)
    for _ in range(64):
        bits = rng.integers(0, 2, size=q.n)
        label = "".join(str(int(bits[i])) for i in range(q.n - 1, -1, -1))
        ising = float(np.real(Statevector.from_label(label).expectation_value(op))) + offset
        assert abs(ising - q.energy(bits)) < 1e-9


def test_connected_components_partition_all_nodes():
    prob = _toy_problem()
    comps = prob.connected_components()
    covered = sorted(i for c in comps for i in c)
    assert covered == list(range(prob.n))
