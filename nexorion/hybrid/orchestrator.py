"""End-to-end hybrid scheduling orchestrator.

Ties the layers together into the pipeline of the white paper (Section 3.1):

    propagate + generate access windows  (constraint generation)
        -> build conflict-graph QUBO
        -> QAOA warm-start                (quantum layer; cloud NISQ analogue)
        -> classical MILP refinement      (exact solve from the warm-start)
        -> schedule

with two operational guarantees the white paper stresses:

* **Graceful degradation** - if quantum compute is unavailable or exceeds its
  time budget, the pipeline falls back to a pure-classical warm-start and the
  MILP still returns an optimal schedule ("mission assurance is preserved").
* **Real-time re-planning** - after a disruption (jammed/degraded satellites,
  new high-priority requests) the schedule is recomputed within a tight budget
  by warm-starting from the previous plan ("sub-minute re-planning across a
  degraded constellation configuration", Use Case 2).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from ..config import PipelineConfig
from ..model import Scenario, Constellation, TaskingRequest
from ..orbital.propagator import Propagator
from ..orbital.access import build_opportunities, Opportunity
from ..scheduling.problem import SchedulingProblem, compute_downlink_capacity
from ..quantum.warmstart import build_warm_start, WarmStart
from ..quantum.qaoa import qaoa_available
from ..classical.milp import solve_milp, MILPResult
from ..classical.heuristic import heuristic_schedule


@dataclass
class ScheduledObservation:
    """One observation in the final plan (a selected opportunity, flattened)."""

    sat_id: str
    request_id: str
    target_id: str
    start: datetime
    end: datetime
    value: float
    off_nadir_deg: float
    data_volume_gb: float


@dataclass
class ScheduleResult:
    """The outcome of a scheduling solve."""

    method: str                       # 'hybrid' | 'classical' | 'heuristic'
    total_value: float
    num_scheduled: int
    num_requests_served: int
    feasible: bool
    optimal: bool
    observations: list[ScheduledObservation] = field(default_factory=list)
    assignment: np.ndarray | None = field(default=None, repr=False)
    # provenance / timings
    quantum_used: bool = False
    fell_back: bool = False
    prepare_time_s: float = 0.0
    warm_start_time_s: float = 0.0
    solve_time_s: float = 0.0
    total_time_s: float = 0.0
    warm_start: WarmStart | None = field(default=None, repr=False)
    milp: MILPResult | None = field(default=None, repr=False)
    notes: str = ""

    def per_satellite(self) -> dict[str, list[ScheduledObservation]]:
        out: dict[str, list[ScheduledObservation]] = {}
        for o in sorted(self.observations, key=lambda x: (x.sat_id, x.start)):
            out.setdefault(o.sat_id, []).append(o)
        return out


class HybridScheduler:
    """Plan a scenario with the hybrid quantum-classical pipeline."""

    def __init__(self, scenario: Scenario, config: PipelineConfig | None = None):
        self.scenario = scenario
        self.config = config or PipelineConfig()
        self.propagator: Propagator | None = None
        self.eph = None
        self.opportunities: list[Opportunity] = []
        self.problem: SchedulingProblem | None = None
        self._prepare_time = 0.0

    # ------------------------------------------------------------------ #
    # Stage 1: constraint generation
    # ------------------------------------------------------------------ #
    def prepare(self) -> SchedulingProblem:
        """Propagate, generate access windows, and build the scheduling problem."""
        t0 = time.time()
        self.propagator = Propagator(self.scenario.constellation)
        self.eph = self.propagator.propagate_grid(
            self.scenario.horizon_start,
            self.scenario.horizon_end,
            self.config.access.time_step_s,
        )
        self.opportunities = build_opportunities(
            self.scenario, self.eph, self.config.access, prop=self.propagator
        )
        downlink = compute_downlink_capacity(self.scenario, self.eph, self.config.access)
        self.problem = SchedulingProblem(
            self.opportunities,
            self.scenario.constellation,
            self.config.scheduling,
            downlink_capacity=downlink,
        )
        self._prepare_time = time.time() - t0
        return self.problem

    # ------------------------------------------------------------------ #
    # Stage 2: solve
    # ------------------------------------------------------------------ #
    def solve(self, method: str = "hybrid") -> ScheduleResult:
        """Solve the prepared problem with the requested method."""
        if self.problem is None:
            self.prepare()
        if method == "hybrid":
            return self._solve_hybrid()
        if method == "classical":
            return self._solve_classical()
        if method == "heuristic":
            return self._solve_heuristic()
        raise ValueError(f"unknown method {method!r}")

    # -- hybrid -------------------------------------------------------- #
    def _solve_hybrid(self) -> ScheduleResult:
        prob = self.problem
        t_start = time.time()
        want_quantum = self.config.hybrid.use_quantum
        have_quantum = want_quantum and qaoa_available()
        fell_back = want_quantum and not have_quantum

        t0 = time.time()
        try:
            ws = build_warm_start(
                prob,
                self.config.qaoa,
                use_quantum=have_quantum,
                timeout_s=self.config.hybrid.quantum_timeout_s,
            )
        except Exception as exc:  # any quantum failure -> classical warm-start
            ws = build_warm_start(prob, self.config.qaoa, use_quantum=False)
            fell_back = True
            ws.source["error"] = str(exc)  # type: ignore[index]
        warm_time = time.time() - t0

        # If quantum was requested but contributed nothing, record the fall-back.
        if want_quantum and not ws.quantum_used:
            fell_back = True

        milp = solve_milp(
            prob,
            warm_start=ws,
            time_limit_s=self.config.hybrid.milp_time_limit_s,
            gap_rel=self.config.hybrid.milp_gap,
        )
        result = self._assemble(
            "hybrid", milp.assignment, milp=milp, warm_start=ws,
            warm_time=warm_time, solve_time=milp.solve_time_s,
            quantum_used=ws.quantum_used, fell_back=fell_back,
        )
        result.total_time_s = time.time() - t_start + self._prepare_time
        if fell_back:
            result.notes = "quantum unavailable/idle - fell back to classical warm-start"
        return result

    # -- pure classical (exact baseline) ------------------------------- #
    def _solve_classical(self) -> ScheduleResult:
        prob = self.problem
        t_start = time.time()
        milp = solve_milp(
            prob, warm_start=None,
            time_limit_s=self.config.hybrid.milp_time_limit_s,
            gap_rel=self.config.hybrid.milp_gap,
        )
        result = self._assemble(
            "classical", milp.assignment, milp=milp, warm_start=None,
            warm_time=0.0, solve_time=milp.solve_time_s,
            quantum_used=False, fell_back=False,
        )
        result.total_time_s = time.time() - t_start + self._prepare_time
        return result

    # -- heuristic (operator baseline) --------------------------------- #
    def _solve_heuristic(self) -> ScheduleResult:
        prob = self.problem
        t_start = time.time()
        t0 = time.time()
        x = heuristic_schedule(prob)
        solve_time = time.time() - t0
        result = self._assemble(
            "heuristic", x, milp=None, warm_start=None,
            warm_time=0.0, solve_time=solve_time,
            quantum_used=False, fell_back=False,
        )
        result.optimal = False  # heuristic carries no optimality certificate
        result.total_time_s = time.time() - t_start + self._prepare_time
        return result

    # ------------------------------------------------------------------ #
    # Stage 3: real-time re-planning
    # ------------------------------------------------------------------ #
    def replan(
        self,
        previous: ScheduleResult,
        degraded_sat_ids: list[str] | None = None,
        new_requests: list[TaskingRequest] | None = None,
        time_limit_s: float | None = None,
        use_quantum: bool = False,
    ) -> ScheduleResult:
        """Recompute the schedule after a disruption, warm-started from ``previous``.

        ``degraded_sat_ids`` are removed from the constellation (jammed / lost);
        ``new_requests`` are injected (e.g. urgent tasking).  The previous plan
        seeds the MILP, so re-optimisation converges within a tight budget -
        the white paper's sub-minute resilient re-planning.
        """
        degraded = set(degraded_sat_ids or [])
        t_start = time.time()

        # Build the perturbed scenario.
        surviving = [s for s in self.scenario.constellation.satellites if s.id not in degraded]
        new_con = Constellation(surviving, list(self.scenario.constellation.ground_stations))
        requests = list(self.scenario.requests) + list(new_requests or [])
        perturbed = Scenario(
            name=self.scenario.name + "+replan",
            constellation=new_con,
            requests=requests,
            horizon_start=self.scenario.horizon_start,
            horizon_end=self.scenario.horizon_end,
        )

        sub = HybridScheduler(perturbed, self.config)
        prob = sub.prepare()

        # Seed from the previous plan: re-select any (sat, request) still available.
        prev_pairs = {(o.sat_id, o.request_id) for o in previous.observations
                      if o.sat_id not in degraded}
        seed = np.zeros(prob.n, dtype=int)
        for i, opp in enumerate(prob.opportunities):
            if (opp.sat_id, opp.request_id) in prev_pairs:
                seed[i] = 1
        seed = prob.repair(seed)

        tl = time_limit_s if time_limit_s is not None else self.config.hybrid.realtime_milp_time_limit_s

        if use_quantum and qaoa_available():
            ws = build_warm_start(prob, self.config.qaoa, use_quantum=True,
                                  timeout_s=min(self.config.hybrid.quantum_timeout_s, tl))
            # Prefer whichever warm-start is the better incumbent.
            if prob.evaluate(seed).total_value > prob.evaluate(ws.assignment).total_value:
                ws.assignment = seed
            warm = ws
            quantum_used = ws.quantum_used
        else:
            warm = seed
            quantum_used = False

        t0 = time.time()
        milp = solve_milp(prob, warm_start=warm, time_limit_s=tl,
                          gap_rel=self.config.hybrid.milp_gap)
        solve_time = time.time() - t0

        result = sub._assemble(
            "replan", milp.assignment, milp=milp,
            warm_start=warm if isinstance(warm, WarmStart) else None,
            warm_time=0.0, solve_time=solve_time,
            quantum_used=quantum_used, fell_back=not quantum_used and use_quantum,
        )
        result.total_time_s = time.time() - t_start
        result.notes = (
            f"replan: -{len(degraded)} sat, +{len(new_requests or [])} req, "
            f"limit={tl:.1f}s"
        )
        return result

    # ------------------------------------------------------------------ #
    # Assembly helper
    # ------------------------------------------------------------------ #
    def _assemble(
        self, method, assignment, milp, warm_start, warm_time, solve_time,
        quantum_used, fell_back,
    ) -> ScheduleResult:
        prob = self.problem
        ev = prob.evaluate(assignment)
        obs = []
        for i in ev.selected:
            o = prob.opportunities[i]
            obs.append(ScheduledObservation(
                sat_id=o.sat_id, request_id=o.request_id, target_id=o.target_id,
                start=o.start, end=o.end, value=o.value,
                off_nadir_deg=o.off_nadir_deg, data_volume_gb=o.data_volume_gb,
            ))
        served = len({o.request_id for o in obs})
        return ScheduleResult(
            method=method,
            total_value=ev.total_value,
            num_scheduled=ev.num_scheduled,
            num_requests_served=served,
            feasible=ev.feasible,
            optimal=bool(milp.optimal) if milp is not None else False,
            observations=obs,
            assignment=np.asarray(assignment),
            quantum_used=quantum_used,
            fell_back=fell_back,
            prepare_time_s=self._prepare_time,
            warm_start_time_s=warm_time,
            solve_time_s=solve_time,
            warm_start=warm_start,
            milp=milp,
        )
