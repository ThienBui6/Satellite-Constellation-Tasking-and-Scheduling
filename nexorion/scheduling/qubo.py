"""QUBO / Ising construction for the scheduling conflict graph.

The maximum-weight-independent-set core of the scheduling problem is encoded as
a QUBO

    minimise  x^T Q x ,   x in {0,1}^n

with

    Q_ii = -value_i                         (reward for scheduling i)
    Q_ij = +penalty   for every conflict (i, j)

and ``penalty`` chosen strictly greater than the largest single value so that
no optimal solution ever selects a conflicting pair.  The QUBO is then mapped to
an Ising Hamiltonian (a ``SparsePauliOp`` over Pauli-Z operators) for QAOA via
the standard substitution ``x = (1 - z) / 2``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .problem import SchedulingProblem


@dataclass
class QUBO:
    """A QUBO over a (sub)set of opportunity variables.

    ``var_index[k]`` is the global opportunity position represented by local
    qubit/variable ``k``; this lets us build a QUBO for one connected component
    and map its solution back to the full problem.
    """

    Q: np.ndarray            # (n, n) upper-triangular cost matrix
    constant: float          # additive constant (currently 0)
    penalty: float
    var_index: list[int]

    @property
    def n(self) -> int:
        return self.Q.shape[0]

    def energy(self, bits: np.ndarray) -> float:
        """QUBO energy x^T Q x + const for a local 0/1 vector ``bits``."""
        x = np.asarray(bits, dtype=float)
        return float(x @ self.Q @ x + self.constant)


def build_qubo(
    problem: SchedulingProblem,
    var_subset: list[int] | None = None,
    penalty: float | None = None,
) -> QUBO:
    """Build the MWIS QUBO for the whole problem or one variable subset."""
    if var_subset is None:
        var_subset = list(range(problem.n))
    local_of = {g: k for k, g in enumerate(var_subset)}
    k = len(var_subset)

    if penalty is None:
        penalty = problem.config.conflict_penalty_factor * max(problem.max_value(), 1e-9)

    Q = np.zeros((k, k), dtype=float)
    for kk, g in enumerate(var_subset):
        Q[kk, kk] = -problem.values[g]

    subset_set = set(var_subset)
    for i, j in problem.conflicts:
        if i in subset_set and j in subset_set:
            a, b = local_of[i], local_of[j]
            lo, hi = (a, b) if a < b else (b, a)
            Q[lo, hi] += penalty

    return QUBO(Q=Q, constant=0.0, penalty=penalty, var_index=list(var_subset))


def qubo_to_ising(qubo: QUBO):
    """Convert a QUBO to (SparsePauliOp cost operator, energy offset).

    Uses ``x_i = (1 - z_i)/2``.  The returned operator contains only the Z and
    ZZ terms (QAOA ignores the identity); ``offset`` restores the absolute
    energy so callers can report true objective values.
    """
    from qiskit.quantum_info import SparsePauliOp

    Q = qubo.Q
    n = qubo.n
    diag = np.diag(Q).copy()

    # Linear (h) and quadratic (J) Ising coefficients.
    h = np.zeros(n)
    offset = 0.0
    sparse_terms = []

    # Diagonal contributions:  d_i x_i = d_i (1 - z_i)/2
    for i in range(n):
        offset += diag[i] / 2.0
        h[i] += -diag[i] / 2.0

    # Off-diagonal contributions: q_ij x_i x_j = q_ij (1 - z_i - z_j + z_i z_j)/4
    for i in range(n):
        for j in range(i + 1, n):
            q = Q[i, j]
            if q == 0.0:
                continue
            offset += q / 4.0
            h[i] += -q / 4.0
            h[j] += -q / 4.0
            sparse_terms.append(("ZZ", [i, j], q / 4.0))

    for i in range(n):
        if abs(h[i]) > 1e-12:
            sparse_terms.append(("Z", [i], h[i]))

    if not sparse_terms:  # fully isolated single node -> trivial operator
        op = SparsePauliOp.from_list([("I" * max(n, 1), 0.0)])
    else:
        op = SparsePauliOp.from_sparse_list(sparse_terms, num_qubits=n)
    return op.simplify(), float(offset)
