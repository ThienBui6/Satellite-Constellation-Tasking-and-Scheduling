"""Benchmarking harness.

Reproduces the white paper's validation plan (Section 3.2.3): benchmark hybrid
quantum-classical scheduling against a classical MILP baseline *and* a
production-style heuristic at constellation sizes of 10, 50, 100, and 200
satellites, reporting the scheduling-efficiency improvement.

Two studies are provided:

* :func:`run_size_sweep` - value / efficiency / timing across constellation
  sizes for heuristic, classical-exact, and hybrid methods.
* :func:`warm_vs_cold_effort` - MILP search effort (nodes / iterations / time)
  with and without the QAOA warm-start, the analogue of the published
  "30-60% reduction in solver iterations" claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import PipelineConfig
from ..scenarios import build_oversubscribed_scenario
from ..hybrid import HybridScheduler
from ..classical.milp import solve_milp


@dataclass
class BenchmarkResult:
    """Collected rows from a size sweep (one dict per (size, method))."""

    rows: list[dict] = field(default_factory=list)

    def add(self, **kw) -> None:
        self.rows.append(kw)

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.rows)


def _requests_for_size(num_satellites: int) -> int:
    """Scale demand with constellation size to hold oversubscription roughly fixed."""
    return max(60, int(round(num_satellites * 6)))


def run_size_sweep(
    sizes=(10, 50, 100, 200),
    config: PipelineConfig | None = None,
    seed: int = 0,
    horizon_hours: float = 6.0,
    quantum_timeout_s: float = 15.0,
    max_opps_per_request: int = 5,
    power_budget: float = 10.0,
    memory_gb: float = 5.0,
    num_clusters: int = 6,
    verbose: bool = True,
) -> BenchmarkResult:
    """Run heuristic / classical / hybrid across constellation sizes.

    Demand scales with size (``_requests_for_size``) while two things are held
    constant so the heuristic's optimality gap does not collapse as the fleet
    grows: per-satellite budgets stay tight (``power_budget`` -> images/sat =
    power_budget/4, ~demand/capacity = 24/power_budget) and demand stays
    concentrated in a *fixed* small number of hotspot clusters.  Without the
    latter, a larger constellation simply has more scheduling freedom and greedy
    catches up to optimal.  The MILP time budget scales with size so the exact
    baseline still *proves* optimality (the optimal flag is trustworthy after
    the CBC-log fix), giving a meaningful gap to report.
    """
    config = config or PipelineConfig()
    config.hybrid.quantum_timeout_s = quantum_timeout_s
    config.access.max_opportunities_per_request = max_opps_per_request

    result = BenchmarkResult()
    for size in sizes:
        n_req = _requests_for_size(size)
        n_planes = max(1, min(size, round(size ** 0.5)))
        config.hybrid.milp_time_limit_s = max(30.0, size * 1.5)
        scenario = build_oversubscribed_scenario(
            num_satellites=size, num_planes=n_planes, num_requests=n_req,
            num_clusters=num_clusters, horizon_hours=horizon_hours,
            power_budget=power_budget, memory_gb=memory_gb,
            cluster_spread_deg=2.0, seed=seed,
        )
        sched = HybridScheduler(scenario, config)
        prob = sched.prepare()

        heur = sched.solve("heuristic")
        clas = sched.solve("classical")
        hyb = sched.solve("hybrid")

        baseline = heur.total_value or 1.0
        opt = clas.total_value or 1.0
        for r, label in ((heur, "heuristic"), (clas, "classical"), (hyb, "hybrid")):
            ws = r.warm_start
            result.add(
                size=size,
                requests=n_req,
                opportunities=prob.n,
                conflicts=len(prob.conflicts),
                method=label,
                value=round(r.total_value, 2),
                scheduled=r.num_scheduled,
                served=r.num_requests_served,
                optimal=r.optimal,
                gain_vs_heuristic_pct=round(100 * (r.total_value - baseline) / opt, 2),
                quantum_used=r.quantum_used,
                qaoa_blocks=(ws.qaoa_blocks if ws else 0),
                prepare_s=round(r.prepare_time_s, 2),
                solve_s=round(r.solve_time_s, 3),
                total_s=round(r.total_time_s, 2),
            )
        if verbose:
            gain = 100 * (hyb.total_value - baseline) / opt
            print(
                f"[{size:>3} sat] opps={prob.n:<5d} conflicts={len(prob.conflicts):<6d} "
                f"heuristic={heur.total_value:7.1f}  optimal={clas.total_value:7.1f}  "
                f"hybrid={hyb.total_value:7.1f}  efficiency_gain={gain:5.1f}%  "
                f"(prep {sched._prepare_time:4.1f}s, qaoa_blocks={hyb.warm_start.qaoa_blocks if hyb.warm_start else 0})"
            )
    return result


def warm_vs_cold_effort(
    size: int = 60,
    config: PipelineConfig | None = None,
    seed: int = 0,
    horizon_hours: float = 6.0,
    quantum_timeout_s: float = 20.0,
    disable_presolve: bool = False,
) -> dict:
    """Measure MILP search effort with vs without the QAOA warm-start.

    On instances where the LP relaxation is tight, CBC may solve at the root for
    both; the comparison is reported honestly either way.
    """
    config = config or PipelineConfig()
    config.hybrid.quantum_timeout_s = quantum_timeout_s
    config.access.max_opportunities_per_request = 5
    scenario = build_oversubscribed_scenario(
        num_satellites=size, num_planes=max(1, round(size ** 0.5)),
        num_requests=_requests_for_size(size),
        num_clusters=max(4, size // 12), horizon_hours=horizon_hours, seed=seed,
    )
    sched = HybridScheduler(scenario, config)
    prob = sched.prepare()

    from ..quantum.warmstart import build_warm_start
    ws = build_warm_start(prob, config.qaoa, use_quantum=config.hybrid.use_quantum,
                          timeout_s=quantum_timeout_s)

    # Optionally disable CBC's cut generation and primal heuristics to isolate
    # the warm-start's effect on the raw branch-and-bound tree (the regime in
    # which the published "iteration reduction" is measured).  With cuts on,
    # CBC typically closes the gap at the root for both.
    opts = (["-cuts", "off", "-heuristics", "off", "-preprocess", "off"]
            if disable_presolve else None)
    cold = solve_milp(prob, warm_start=None, time_limit_s=config.hybrid.milp_time_limit_s,
                      cbc_options=opts)
    warm = solve_milp(prob, warm_start=ws, time_limit_s=config.hybrid.milp_time_limit_s,
                      cbc_options=opts)

    def red(a, b):
        if a in (None, 0) or b is None:
            return None
        return round(100 * (a - b) / a, 1)

    return {
        "size": size,
        "opportunities": prob.n,
        "conflicts": len(prob.conflicts),
        "cold_value": cold.value,
        "warm_value": warm.value,
        "cold_nodes": cold.nodes,
        "warm_nodes": warm.nodes,
        "cold_iters": cold.iterations,
        "warm_iters": warm.iterations,
        "node_reduction_pct": red(cold.nodes, warm.nodes),
        "iter_reduction_pct": red(cold.iterations, warm.iterations),
        "cold_time_s": round(cold.solve_time_s, 3),
        "warm_time_s": round(warm.solve_time_s, 3),
        "warm_start_value": round(prob.evaluate(ws.assignment).total_value, 2),
        "qaoa_blocks": ws.qaoa_blocks,
    }


def format_table(result: BenchmarkResult) -> str:
    """Render a size-sweep result as a compact text table."""
    df = result.to_dataframe()
    cols = ["size", "method", "value", "scheduled", "served", "optimal",
            "gain_vs_heuristic_pct", "quantum_used", "qaoa_blocks", "total_s"]
    df = df[cols]
    return df.to_string(index=False)
