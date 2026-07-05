"""Warm-start assembly: turn per-component QAOA output into an MILP initialisation.

This is the "parameter-transfer layer that converts quantum measurements into
classical solver initial conditions" named in the white paper (Section 3.1.3).

The conflict graph is split into connected components (independent subproblems).
Each component is either:

* solved by QAOA (size <= ``max_qubits``, quantum enabled, within time budget), or
* pre-solved by a classical greedy MWIS (oversized component, quantum disabled,
  or quantum budget exhausted).

The per-component bitstrings are concatenated into a full feasible-by-construction
assignment used as the MILP MIP-start, and the QAOA marginals are exposed so the
MILP can optionally *fix* high-confidence variables to shrink the search.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..config import QAOAConfig
from ..scheduling.problem import SchedulingProblem
from ..scheduling.qubo import build_qubo
from .qaoa import solve_qaoa_component, qaoa_available


@dataclass
class WarmStart:
    """A full warm-start for the MILP, with provenance and confidence."""

    assignment: np.ndarray                 # (n,) 0/1 starting point
    marginals: np.ndarray                  # (n,) P(x=1); 0.5 = unknown
    source: dict[int, str] = field(default_factory=dict)   # pos -> 'qaoa'|'greedy'|'trivial'
    # statistics
    components_total: int = 0
    components_partitioned: int = 0
    qaoa_blocks: int = 0               # subproblems actually solved by QAOA
    greedy_blocks: int = 0             # subproblems solved by classical greedy
    max_qubits_used: int = 0
    circuit_evaluations: int = 0
    quantum_time_s: float = 0.0
    quantum_used: bool = False

    def confident_ones(self, eps: float) -> list[int]:
        return [i for i in range(len(self.assignment)) if self.marginals[i] >= 1.0 - eps]

    def confident_zeros(self, eps: float) -> list[int]:
        return [i for i in range(len(self.assignment)) if self.marginals[i] <= eps]


def _greedy_component(problem: SchedulingProblem, subset: list[int]) -> dict[int, int]:
    """Greedy maximum-weight independent set on one subset (value-descending)."""
    order = sorted(subset, key=lambda i: problem.values[i], reverse=True)
    chosen: set[int] = set()
    blocked: set[int] = set()
    subset_set = set(subset)
    for i in order:
        if i in blocked:
            continue
        chosen.add(i)
        blocked |= problem.neighbors(i) & subset_set
    return {i: (1 if i in chosen else 0) for i in subset}


def _partition_component(
    problem: SchedulingProblem, comp: list[int], max_size: int
) -> list[list[int]]:
    """Split a large component into connected blocks of size <= ``max_size``.

    Blocks are grown breadth-first from the highest-degree remaining seed, which
    keeps densely-conflicting nodes together and minimises the number of conflict
    edges cut between blocks (those residual edges are reconciled later by the
    global repair and the MILP).
    """
    if len(comp) <= max_size:
        return [list(comp)]
    comp_set = set(comp)
    deg = {i: len(problem.neighbors(i) & comp_set) for i in comp}
    remaining = set(comp)
    blocks: list[list[int]] = []
    while remaining:
        seed = max(remaining, key=lambda i: deg[i])
        block: list[int] = []
        queued = {seed}
        frontier = deque([seed])
        while frontier and len(block) < max_size:
            u = frontier.popleft()
            if u not in remaining:
                continue
            block.append(u)
            remaining.discard(u)
            nbrs = sorted(
                (v for v in problem.neighbors(u) if v in remaining and v not in queued),
                key=lambda v: deg[v],
                reverse=True,
            )
            for v in nbrs:
                queued.add(v)
                frontier.append(v)
        blocks.append(block)
    return blocks


def build_warm_start(
    problem: SchedulingProblem,
    config: QAOAConfig | None = None,
    use_quantum: bool = True,
    timeout_s: float = 60.0,
    polish: bool = True,
) -> WarmStart:
    """Build an MILP warm-start, using QAOA where it is tractable.

    With ``polish`` the assembled assignment gets a cheap classical local-search
    pass so the warm-start handed to the MILP is a strong feasible incumbent -
    the QAOA-block decisions refined by classical hill-climbing.
    """
    config = config or QAOAConfig()
    n = problem.n
    assignment = np.zeros(n, dtype=int)
    marginals = np.full(n, 0.5, dtype=float)
    source: dict[int, str] = {}

    quantum_on = use_quantum and qaoa_available()
    components = problem.connected_components()

    ws = WarmStart(
        assignment=assignment,
        marginals=marginals,
        source=source,
        components_total=len(components),
        quantum_used=False,
    )

    # Decompose into solve units: small components whole, large ones partitioned
    # into NISQ-sized blocks.  Smallest-first so the time budget buys the most
    # genuine QAOA coverage before falling back to classical pre-solve.
    block_cap = min(config.max_qubits, config.partition_size) if quantum_on else config.max_qubits
    units: list[list[int]] = []
    for comp in components:
        if quantum_on and len(comp) > config.max_qubits:
            blocks = _partition_component(problem, comp, block_cap)
            units.extend(blocks)
            ws.components_partitioned += 1
        else:
            units.append(list(comp))
    units.sort(key=len)

    spent = 0.0
    for unit in units:
        size = len(unit)
        use_qaoa_here = quantum_on and size <= config.max_qubits and spent < timeout_s
        if use_qaoa_here:
            qubo = build_qubo(problem, var_subset=unit)
            t0 = time.time()
            res = solve_qaoa_component(qubo, config)
            spent += time.time() - t0
            if res.success:
                for g in unit:
                    assignment[g] = res.bitstring[g]
                    marginals[g] = res.marginals[g]
                    source[g] = "qaoa" if size > 1 else "trivial"
                ws.qaoa_blocks += 1
                ws.circuit_evaluations += res.circuit_evaluations
                ws.max_qubits_used = max(ws.max_qubits_used, res.num_qubits)
                ws.quantum_used = ws.quantum_used or size > 1
                continue
        # Classical greedy pre-solve for this unit.
        bits = _greedy_component(problem, unit)
        for g, b in bits.items():
            assignment[g] = b
            marginals[g] = float(b)  # greedy is a hard decision
            source[g] = "greedy"
        ws.greedy_blocks += 1

    # Project onto the feasible set so the warm-start is a valid MILP incumbent
    # (QAOA blocks that land in a local minimum, or conflict edges cut between
    # blocks, are reconciled here; budgets are enforced too).
    feasible = problem.repair(assignment)
    if polish:
        # Lazy import avoids a quantum<->classical import cycle.
        from ..classical.heuristic import local_search

        feasible = problem.repair(local_search(problem, feasible))
    ws.assignment = feasible
    ws.quantum_time_s = spent
    return ws
