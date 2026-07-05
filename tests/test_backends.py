"""QAOA backend abstraction tests."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from nexorion.config import QAOAConfig
from nexorion.model import Constellation
from nexorion.scheduling.problem import SchedulingProblem
from nexorion.scheduling.qubo import build_qubo
from nexorion.quantum.qaoa import solve_qaoa_component
from nexorion.quantum.backends import (
    make_backend, StatevectorBackend, PrimitiveBackend, QAOABackend,
)
from tests.conftest import make_satellite, toy_opportunity


def _triangle_qubo():
    sat = make_satellite("SAT-A", slew_rate_deg_s=0.1)
    opps = [
        toy_opportunity(0, "SAT-A", "R0", 0.0, dur_s=30.0, value=3.0, pointing=(1, 0, 0)),
        toy_opportunity(1, "SAT-A", "R1", 1.0, dur_s=30.0, value=2.0, pointing=(0, 1, 0)),
        toy_opportunity(2, "SAT-A", "R2", 2.0, dur_s=30.0, value=2.0, pointing=(0, 0, 1)),
    ]
    prob = SchedulingProblem(opps, Constellation([sat]))
    return build_qubo(prob)


def _brute_force(q):
    return min(itertools.product([0, 1], repeat=q.n), key=lambda b: q.energy(np.array(b)))


def test_factory_types_and_unknown():
    assert isinstance(make_backend("statevector"), StatevectorBackend)
    assert isinstance(make_backend("primitive"), PrimitiveBackend)
    assert make_backend("statevector").exact is True
    with pytest.raises(ValueError):
        make_backend("does-not-exist")


def test_statevector_backend_finds_optimum():
    q = _triangle_qubo()
    res = solve_qaoa_component(q, QAOAConfig(reps=2, maxiter=100, backend="statevector"))
    bits = np.array([res.bitstring[g] for g in q.var_index])
    assert abs(q.energy(bits) - q.energy(np.array(_brute_force(q)))) < 1e-6


def test_primitive_backend_matches_statevector():
    q = _triangle_qubo()
    res = solve_qaoa_component(q, QAOAConfig(reps=2, maxiter=100, shots=4096,
                                            backend="primitive"))
    bits = np.array([res.bitstring[g] for g in q.var_index])
    # Shot-based V2 primitives must still recover the (small) MWIS optimum.
    assert abs(q.energy(bits) - q.energy(np.array(_brute_force(q)))) < 1e-6


def test_optional_backends_fail_gracefully():
    # These deps are not installed here; the factory must raise a clear error,
    # not an opaque ImportError.
    for name in ("aer", "ibm_runtime"):
        try:
            make_backend(name)
        except RuntimeError as exc:
            assert name.split("_")[0] in str(exc).lower()
        except Exception as exc:  # pragma: no cover
            pytest.fail(f"{name} raised {type(exc).__name__}, expected RuntimeError")
        else:  # pragma: no cover - would only happen if the dep is installed
            pass
