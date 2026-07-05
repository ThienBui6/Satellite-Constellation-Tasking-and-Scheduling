"""The scheduling optimisation problem.

The tasking problem is cast as a **maximum-weight independent set (MWIS)** on a
conflict graph, augmented with per-satellite knapsack budgets - exactly the
formulation used in the agile-EO quantum-annealing literature (Stollenwerk et
al., 2021) referenced by the white paper.

* One binary variable per :class:`Opportunity` (image it, or not).
* Objective: maximise the total value of selected observations.
* Conflict edges (``x_i + x_j <= 1``) encode:
    - request uniqueness  (image each target at most once),
    - slew / temporal exclusion on a shared satellite.
* Knapsack constraints encode per-satellite on-board memory / downlink volume
  and energy budgets (the "downlink contention" and power terms).

The conflict graph is the hard combinatorial core handed to QAOA; the knapsack
budgets are enforced exactly in the MILP refinement (Section 3.2 of the white
paper: "QUBO encoding ... warm-start handover to a classical mixed-integer
solver").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict, deque

import numpy as np

from ..config import SchedulingConfig, DEG
from ..model import Constellation
from ..orbital.access import Opportunity


@dataclass
class ScheduleEvaluation:
    """Result of scoring a 0/1 assignment against the problem."""

    total_value: float
    num_scheduled: int
    feasible: bool
    conflict_violations: int
    budget_violations: int
    selected: list[int] = field(default_factory=list)  # opportunity positions


class SchedulingProblem:
    """An MWIS-with-budgets scheduling instance built from opportunities."""

    def __init__(
        self,
        opportunities: list[Opportunity],
        constellation: Constellation,
        config: SchedulingConfig | None = None,
        downlink_capacity: dict[str, float] | None = None,
    ):
        self.opportunities = list(opportunities)
        self.config = config or SchedulingConfig()
        self.n = len(self.opportunities)
        self.constellation = constellation

        self.values = np.array([o.value for o in self.opportunities], dtype=float)
        self.data_volume = np.array(
            [o.data_volume_gb for o in self.opportunities], dtype=float
        )

        # Index helpers -------------------------------------------------- #
        self.request_groups: dict[str, list[int]] = defaultdict(list)
        self.sat_groups: dict[str, list[int]] = defaultdict(list)
        for i, o in enumerate(self.opportunities):
            self.request_groups[o.request_id].append(i)
            self.sat_groups[o.sat_id].append(i)

        # Per-satellite budgets ----------------------------------------- #
        self.sat_data_capacity: dict[str, float] = {}
        self.sat_power_capacity: dict[str, float] = {}  # max #images (energy/img)
        self.power_cost = np.ones(self.n, dtype=float)
        for sat in constellation.satellites:
            mem = sat.memory_gb
            if downlink_capacity is not None and sat.id in downlink_capacity:
                mem = min(mem, downlink_capacity[sat.id])
            self.sat_data_capacity[sat.id] = mem
            self.sat_power_capacity[sat.id] = sat.power_budget / max(
                sat.power_per_image, 1e-9
            )
            for i in self.sat_groups.get(sat.id, []):
                self.power_cost[i] = sat.power_per_image

        # Conflict graph ------------------------------------------------- #
        self.conflicts: list[tuple[int, int]] = self._build_conflicts()
        self._adj: dict[int, set[int]] = defaultdict(set)
        for i, j in self.conflicts:
            self._adj[i].add(j)
            self._adj[j].add(i)

    # ------------------------------------------------------------------ #
    # Conflict construction
    # ------------------------------------------------------------------ #
    def _slew_time_s(self, a: Opportunity, b: Opportunity, slew_rate_deg_s: float) -> float:
        """Time to repoint between two observations on the same satellite."""
        from ..orbital.geometry import angular_separation

        sep_deg = np.rad2deg(angular_separation(a.pointing, b.pointing))
        return sep_deg / max(slew_rate_deg_s, 1e-6) + self.config.slew_settle_s

    def _build_conflicts(self) -> list[tuple[int, int]]:
        edges: set[tuple[int, int]] = set()

        # (1) Request uniqueness: clique within each request group.
        for idxs in self.request_groups.values():
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    edges.add((min(idxs[a], idxs[b]), max(idxs[a], idxs[b])))

        # (2) Slew / temporal exclusion within each satellite.
        slew_rate = {s.id: s.slew_rate_deg_s for s in self.constellation.satellites}
        for sat_id, idxs in self.sat_groups.items():
            rate = slew_rate.get(sat_id, 2.0)
            ordered = sorted(idxs, key=lambda i: self.opportunities[i].mid_time)
            for a in range(len(ordered)):
                ia = ordered[a]
                oa = self.opportunities[ia]
                for b in range(a + 1, len(ordered)):
                    ib = ordered[b]
                    ob = self.opportunities[ib]
                    # Temporal overlap?
                    if oa.start < ob.end and ob.start < oa.end:
                        edges.add((min(ia, ib), max(ia, ib)))
                        continue
                    # Otherwise check the slew gap between consecutive dwells.
                    gap = (ob.start - oa.end).total_seconds()
                    if gap < 0:
                        gap = (oa.start - ob.end).total_seconds()
                    if gap < self._slew_time_s(oa, ob, rate):
                        edges.add((min(ia, ib), max(ia, ib)))
                    else:
                        # Ordered by time, so no later opportunity will be closer;
                        # but values further out may still conflict via overlap on
                        # long dwells, so we do not break.
                        pass
        return sorted(edges)

    # ------------------------------------------------------------------ #
    # Graph utilities (used by the QAOA decomposition)
    # ------------------------------------------------------------------ #
    def neighbors(self, i: int) -> set[int]:
        return self._adj[i]

    def connected_components(self) -> list[list[int]]:
        """Connected components of the conflict graph (independent subproblems)."""
        seen = [False] * self.n
        comps: list[list[int]] = []
        for s in range(self.n):
            if seen[s]:
                continue
            comp: list[int] = []
            q = deque([s])
            seen[s] = True
            while q:
                u = q.popleft()
                comp.append(u)
                for v in self._adj[u]:
                    if not seen[v]:
                        seen[v] = True
                        q.append(v)
            comps.append(sorted(comp))
        return comps

    def max_value(self) -> float:
        return float(self.values.max()) if self.n else 0.0

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self, x) -> ScheduleEvaluation:
        """Score a 0/1 assignment (array or iterable of positions/bools)."""
        xb = self._as_bool_array(x)
        selected = [i for i in range(self.n) if xb[i]]

        conflict_viol = sum(1 for i, j in self.conflicts if xb[i] and xb[j])

        budget_viol = 0
        for sat_id, idxs in self.sat_groups.items():
            sel = [i for i in idxs if xb[i]]
            data = sum(self.data_volume[i] for i in sel)
            if data > self.sat_data_capacity.get(sat_id, np.inf) + 1e-9:
                budget_viol += 1
            if len(sel) > self.sat_power_capacity.get(sat_id, np.inf) + 1e-9:
                budget_viol += 1

        total_value = float(self.values[xb].sum())
        feasible = conflict_viol == 0 and budget_viol == 0
        return ScheduleEvaluation(
            total_value=total_value,
            num_scheduled=len(selected),
            feasible=feasible,
            conflict_violations=conflict_viol,
            budget_violations=budget_viol,
            selected=selected,
        )

    def repair(self, x) -> np.ndarray:
        """Project an assignment onto the feasible set (drop-based).

        Resolves conflict-edge violations and per-satellite budget overflows by
        dropping the lowest-value offending observations, yielding a feasible
        independent set.  Used to make any warm-start a valid MILP incumbent.
        """
        xb = self._as_bool_array(x).copy()

        # (1) Conflict repair: keep value-descending, drop on conflict.
        selected = sorted(
            (i for i in range(self.n) if xb[i]),
            key=lambda i: self.values[i],
            reverse=True,
        )
        kept: set[int] = set()
        for i in selected:
            if self._adj[i] & kept:
                xb[i] = False
            else:
                kept.add(i)

        # (2) Budget repair: drop worst observations until within budget.
        for sat_id, idxs in self.sat_groups.items():
            cap = self.sat_data_capacity.get(sat_id, np.inf)
            sel = sorted((i for i in idxs if xb[i]), key=lambda i: self.values[i])
            data = sum(self.data_volume[i] for i in sel)
            for i in sel:
                if data <= cap + 1e-9:
                    break
                xb[i] = False
                data -= self.data_volume[i]
            powcap = self.sat_power_capacity.get(sat_id, np.inf)
            sel = sorted((i for i in idxs if xb[i]), key=lambda i: self.values[i])
            excess = len(sel) - int(np.floor(powcap + 1e-9))
            for i in sel[:max(0, excess)]:
                xb[i] = False
        return xb.astype(int)

    def _as_bool_array(self, x) -> np.ndarray:
        arr = np.zeros(self.n, dtype=bool)
        x = np.asarray(list(x)) if not isinstance(x, np.ndarray) else x
        if x.dtype == bool and x.shape == (self.n,):
            return x.copy()
        if x.shape == (self.n,):
            arr[:] = x > 0.5
            return arr
        # Treat as a list of selected positions.
        for i in x:
            arr[int(i)] = True
        return arr


# --------------------------------------------------------------------------- #
# Downlink capacity from ground-station passes
# --------------------------------------------------------------------------- #
def compute_downlink_capacity(
    scenario,
    eph,
    access_config,
    downlink_rate_gbps: float = 1.2,
) -> dict[str, float]:
    """Per-satellite downlink volume (GB) available over the horizon.

    Sums the duration of every ground-station pass (above the station elevation
    mask) and multiplies by the downlink data rate.  This is the budget that
    bounds how much imagery each satellite can usefully collect - the
    "downlink contention" term, modelled at per-satellite granularity.
    """
    from ..orbital.access import compute_access_windows
    from ..model import GroundTarget

    rate_gb_s = downlink_rate_gbps / 8.0
    cfg = access_config
    # Re-use the elevation-mask machinery with the station mask.
    station_cfg = type(cfg)(
        time_step_s=cfg.time_step_s,
        refine_step_s=cfg.refine_step_s,
        min_elevation_deg=cfg.min_gs_elevation_deg,
        min_gs_elevation_deg=cfg.min_gs_elevation_deg,
        max_off_nadir_deg=90.0,  # downlink antenna is not off-nadir limited
    )
    capacity: dict[str, float] = {}
    for sat in scenario.constellation.satellites:
        total_s = 0.0
        for gs in scenario.constellation.ground_stations:
            pseudo = GroundTarget(id=gs.id, lat_deg=gs.lat_deg, lon_deg=gs.lon_deg,
                                  alt_m=gs.alt_m, name=gs.name)
            for w in compute_access_windows(eph, sat, pseudo, station_cfg):
                total_s += w.duration_s
        capacity[sat.id] = total_s * rate_gb_s
    return capacity
