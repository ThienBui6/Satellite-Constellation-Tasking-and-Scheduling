"""QAOA solver for a single conflict-graph component.

This is the quantum step of the hybrid pipeline.  For a connected component of
the conflict graph we:

1. build the Ising cost operator (``SparsePauliOp``),
2. construct the QAOA ansatz of depth ``p`` (``QAOAAnsatz``),
3. optimise the (beta, gamma) variational parameters with a classical optimiser
   (the variational outer loop), evaluating the energy by exact statevector
   simulation, and
4. read out the per-variable marginals and the lowest-energy sampled bitstring.

The output is *not* used as a final schedule - it is the warm-start handed to
the classical MILP (white paper Section 3.1.2).  Exact statevector simulation
stands in for NISQ hardware; ``QAOAConfig.shots`` enables a sampled read-out
mode for realism, but the default exact path is deterministic and noise-free.

Components larger than ``QAOAConfig.max_qubits`` are declined here (``success``
is False) so the orchestrator can route them to the classical warm-start path -
the analogue of QAOA running on bounded-width hardware while large blocks fall
back to classical pre-solve.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..config import QAOAConfig
from ..scheduling.qubo import QUBO, qubo_to_ising


def qaoa_available() -> bool:
    """Whether the qiskit primitives needed for QAOA import successfully."""
    try:
        from qiskit.circuit.library import QAOAAnsatz  # noqa: F401
        from qiskit.quantum_info import Statevector  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class QAOAComponentResult:
    """QAOA outcome for one component, expressed in *global* opportunity ids."""

    var_index: list[int]              # global opportunity positions
    bitstring: dict[int, int]         # global position -> 0/1 (best sampled)
    marginals: dict[int, float]       # global position -> P(x=1)
    energy: float                     # QUBO energy of the chosen bitstring
    num_qubits: int
    circuit_evaluations: int
    optimal_params: np.ndarray = field(default=None, repr=False)
    success: bool = True
    elapsed_s: float = 0.0


def _initial_params(reps: int, rng: np.random.Generator) -> np.ndarray:
    """Heuristic + jittered start for (betas, gammas).

    QAOAAnsatz orders parameters as [beta_0..beta_{p-1}, gamma_0..gamma_{p-1}].
    A linear ramp (gamma increasing, beta decreasing) is a well-known robust
    initialisation; we add small jitter for multi-start diversity.
    """
    betas = np.linspace(0.5, 0.1, reps) + rng.normal(0, 0.05, reps)
    gammas = np.linspace(0.1, 0.5, reps) + rng.normal(0, 0.05, reps)
    return np.concatenate([betas, gammas])


def solve_qaoa_component(
    qubo: QUBO,
    config: QAOAConfig | None = None,
    restarts: int | None = None,
    backend=None,
) -> QAOAComponentResult:
    """Run QAOA on one component QUBO and return a warm-start fragment.

    ``backend`` is an optional :class:`~nexorion.quantum.backends.QAOABackend`;
    if omitted it is built from ``config.backend`` (default exact statevector).
    """
    from qiskit.circuit.library import QAOAAnsatz
    from scipy.optimize import minimize
    from .backends import make_backend

    config = config or QAOAConfig()
    if restarts is None:
        restarts = config.restarts
    if backend is None:
        backend = make_backend(config.backend, shots=config.shots, seed=config.seed,
                               **config.backend_options)
    t0 = time.time()
    n = qubo.n
    gpos = qubo.var_index

    # ---- Trivial component: a single isolated node ---------------------- #
    if n == 1:
        bit = 1 if qubo.Q[0, 0] < 0 else 0
        return QAOAComponentResult(
            var_index=list(gpos),
            bitstring={gpos[0]: bit},
            marginals={gpos[0]: float(bit)},
            energy=qubo.energy(np.array([bit])),
            num_qubits=1,
            circuit_evaluations=0,
            success=True,
            elapsed_s=time.time() - t0,
        )

    # ---- Decline oversized components (handled classically upstream) ---- #
    if n > config.max_qubits:
        return QAOAComponentResult(
            var_index=list(gpos),
            bitstring={},
            marginals={},
            energy=np.nan,
            num_qubits=n,
            circuit_evaluations=0,
            success=False,
            elapsed_s=time.time() - t0,
        )

    op, offset = qubo_to_ising(qubo)
    ansatz = QAOAAnsatz(cost_operator=op, reps=config.reps)

    base_energy = backend.energy_evaluator(ansatz, op)
    evals = {"count": 0}

    def energy(theta: np.ndarray) -> float:
        evals["count"] += 1
        return base_energy(theta) + offset

    rng = np.random.default_rng(config.seed)
    best = None
    for _ in range(max(1, restarts)):
        x0 = _initial_params(config.reps, rng)
        res = minimize(
            energy, x0, method=config.optimizer,
            options={"maxiter": config.maxiter},
        )
        if best is None or res.fun < best.fun:
            best = res

    # ---- Read out marginals and the best low-energy bitstring ----------- #
    probs = backend.sample(ansatz, best.x, config.shots)  # {big-endian label: prob}

    marg = np.zeros(n)
    for label, p in probs.items():
        # label[-(i+1)] is qubit i (qiskit little-endian within the string)
        for i in range(n):
            if label[n - 1 - i] == "1":
                marg[i] += p

    # Choose the lowest-QUBO-energy bitstring among the most probable samples.
    top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[: config.shots and 64 or 64]
    best_bits, best_E = None, np.inf
    for label, _p in top:
        bits = np.array([int(label[n - 1 - i]) for i in range(n)])
        E = qubo.energy(bits)
        if E < best_E:
            best_E, best_bits = E, bits

    return QAOAComponentResult(
        var_index=list(gpos),
        bitstring={gpos[i]: int(best_bits[i]) for i in range(n)},
        marginals={gpos[i]: float(marg[i]) for i in range(n)},
        energy=float(best_E),
        num_qubits=n,
        circuit_evaluations=evals["count"],
        optimal_params=best.x,
        success=True,
        elapsed_s=time.time() - t0,
    )
