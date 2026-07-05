"""Classical MILP solver for the tasking problem (PuLP + CBC).

This is both the *baseline* (solved cold) and the *refinement* stage of the
hybrid pipeline (solved from a QAOA warm-start).  The model is the exact
maximum-weight independent set with per-satellite knapsack budgets:

    maximise   sum_i value_i x_i
    s.t.       x_i + x_j <= 1                 for every conflict edge (i, j)
               sum_{i in sat s} vol_i x_i <= data_capacity_s
               sum_{i in sat s} x_i      <= image_capacity_s
               x_i in {0, 1}

A warm-start is supplied to CBC as a MIP start (``setInitialValue`` +
``warmStart=True``).  CBC's log is parsed for the enumerated-node and iteration
counts so the warm-start's effect on search effort - the white paper's
"30-60% reduction in solver iterations" claim - can be measured directly.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from dataclasses import dataclass

import numpy as np
import pulp

from ..scheduling.problem import SchedulingProblem
from ..quantum.warmstart import WarmStart


@dataclass
class MILPResult:
    """Outcome of an MILP solve."""

    assignment: np.ndarray
    value: float
    status: str
    optimal: bool
    solve_time_s: float
    nodes: int | None
    iterations: int | None
    warm_started: bool
    num_fixed: int = 0


_NODES_RE = re.compile(r"Enumerated nodes:\s+(\d+)")
_ITERS_RE = re.compile(r"Total iterations:\s+(\d+)")
_RESULT_RE = re.compile(r"Result - (.+)")


def _parse_cbc_log(path: str) -> tuple[int | None, int | None, str | None]:
    """Extract (nodes, iterations, result_line) from a CBC log file, best-effort."""
    try:
        with open(path, "r", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return None, None, None
    nodes = _NODES_RE.search(text)
    iters = _ITERS_RE.search(text)
    result = _RESULT_RE.search(text)
    return (int(nodes.group(1)) if nodes else None,
            int(iters.group(1)) if iters else None,
            result.group(1).strip() if result else None)


def solve_milp(
    problem: SchedulingProblem,
    warm_start: WarmStart | np.ndarray | None = None,
    time_limit_s: float = 30.0,
    gap_rel: float = 0.0,
    fix_confident_eps: float | None = None,
    cbc_options: list[str] | None = None,
    msg: bool = False,
) -> MILPResult:
    """Solve the tasking MILP, optionally warm-started and variable-fixed.

    Parameters
    ----------
    warm_start:
        A :class:`WarmStart` (uses its assignment + marginals) or a raw 0/1
        vector.  ``None`` solves cold.
    fix_confident_eps:
        If set and ``warm_start`` is a :class:`WarmStart`, variables whose QAOA
        marginal is within ``eps`` of 0 or 1 are *fixed*, shrinking the search
        (used for tight real-time re-planning).  Leaving it ``None`` keeps the
        solve provably exact.
    """
    n = problem.n
    lp = pulp.LpProblem("tasking", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{i:05d}", cat="Binary") for i in range(n)]

    lp += pulp.lpSum(problem.values[i] * x[i] for i in range(n)), "total_value"

    for (i, j) in problem.conflicts:
        lp += x[i] + x[j] <= 1, f"conf_{i}_{j}"

    for sat_id, idxs in problem.sat_groups.items():
        cap = problem.sat_data_capacity.get(sat_id, np.inf)
        if np.isfinite(cap):
            lp += (
                pulp.lpSum(problem.data_volume[i] * x[i] for i in idxs) <= cap,
                f"data_{sat_id}",
            )
        pcap = problem.sat_power_capacity.get(sat_id, np.inf)
        if np.isfinite(pcap):
            lp += pulp.lpSum(x[i] for i in idxs) <= int(np.floor(pcap)), f"img_{sat_id}"

    # ---- Warm-start handover ------------------------------------------ #
    ws_vec = None
    marginals = None
    if warm_start is not None:
        if isinstance(warm_start, WarmStart):
            ws_vec = np.asarray(warm_start.assignment, dtype=int)
            marginals = np.asarray(warm_start.marginals, dtype=float)
        else:
            ws_vec = np.asarray(warm_start, dtype=int)
        for i in range(n):
            x[i].setInitialValue(int(ws_vec[i]))

    num_fixed = 0
    if fix_confident_eps is not None and marginals is not None:
        for i in range(n):
            if marginals[i] >= 1.0 - fix_confident_eps or marginals[i] <= fix_confident_eps:
                x[i].fixValue()
                num_fixed += 1

    # ---- Solve --------------------------------------------------------- #
    log_fd, log_path = tempfile.mkstemp(suffix=".cbc.log")
    os.close(log_fd)
    solver_kwargs = dict(
        msg=msg,
        timeLimit=max(1.0, time_limit_s),
        gapRel=gap_rel,
        warmStart=ws_vec is not None,
    )
    if cbc_options:
        solver_kwargs["options"] = cbc_options
    try:
        solver = pulp.PULP_CBC_CMD(logPath=log_path, **solver_kwargs)
    except TypeError:
        # Older PuLP without logPath support.
        solver = pulp.PULP_CBC_CMD(**solver_kwargs)
        log_path = None

    t0 = time.time()
    status_code = lp.solve(solver)
    solve_time = time.time() - t0

    assignment = np.array(
        [1 if (x[i].value() or 0) > 0.5 else 0 for i in range(n)], dtype=int
    )
    status = pulp.LpStatus[status_code]
    value = float(problem.values[assignment.astype(bool)].sum())

    nodes = iters = None
    result_line = None
    if log_path:
        nodes, iters, result_line = _parse_cbc_log(log_path)
        try:
            os.remove(log_path)
        except OSError:
            pass

    # Optimality must reflect a *proven* optimum, not a time-limited incumbent.
    # CBC writes "Result - Optimal solution found" only when it proves it; a
    # time-out writes "Result - Stopped on time limit".  PuLP's status code can
    # report Optimal even on a time-out, so the CBC log is authoritative when
    # available, with PuLP's solution status as the fallback.
    sol_status = getattr(lp, "sol_status", None)
    if result_line is not None:
        optimal = "optimal" in result_line.lower()
    elif sol_status is not None:
        optimal = sol_status == pulp.constants.LpSolutionOptimal
    else:
        optimal = status == "Optimal"

    # Warm-start floor: CBC does not reliably honour PuLP's MIP start, so on a
    # time-limited solve it can return an incumbent *worse* than the warm start
    # we handed it.  The warm start is itself a feasible solution, so never
    # return worse than it (this never triggers when the solve reaches the true
    # optimum, since the optimum dominates any feasible point).
    if ws_vec is not None and not optimal:
        ws_val = float(problem.values[ws_vec.astype(bool)].sum())
        if ws_val > value + 1e-9 and problem.evaluate(ws_vec).feasible:
            assignment = ws_vec.copy()
            value = ws_val

    return MILPResult(
        assignment=assignment,
        value=value,
        status=status,
        optimal=optimal,
        solve_time_s=solve_time,
        nodes=nodes,
        iterations=iters,
        warm_started=ws_vec is not None,
        num_fixed=num_fixed,
    )
