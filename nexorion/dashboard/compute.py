"""Compute layer for the dashboard.

Turns a flat *scenario spec* (the editor's inputs) into everything the views
need: satellite ground tracks, targets, ground stations, access opportunities,
and - on demand - a schedule.  Results are cached on the spec so that scrubbing
or playing the time slider never re-propagates the constellation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import numpy as np

from ..config import PipelineConfig
from ..model import SensorType
from ..scenarios import build_oversubscribed_scenario, build_mixed_sensor_scenario
from ..orbital.propagator import Propagator
from ..orbital.access import build_opportunities
from ..orbital import geometry
from ..hybrid import HybridScheduler


# --------------------------------------------------------------------------- #
# Spec
# --------------------------------------------------------------------------- #
def default_spec() -> dict:
    """The editor's default scenario inputs."""
    return dict(
        num_satellites=18,
        num_planes=3,
        altitude_km=550.0,
        inclination_deg=53.0,
        sensor="optical",
        num_requests=80,
        num_clusters=5,
        cluster_spread_deg=3.0,
        power_budget=16.0,
        memory_gb=8.0,
        horizon_hours=3.0,
        time_step_s=60.0,
        epoch_iso="2026-01-01T00:00",
        seed=0,
        max_opps_per_request=4,
    )


def _epoch(spec) -> datetime:
    try:
        dt = datetime.fromisoformat(spec["epoch_iso"])
    except (ValueError, KeyError):
        dt = datetime(2026, 1, 1)
    return dt.replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Computed scenario data
# --------------------------------------------------------------------------- #
@dataclass
class ScenarioData:
    spec: dict
    times: list[datetime]
    time_labels: list[str]
    sat_ids: list[str]
    sat_sensor: dict[str, str]
    ground_lat: dict[str, np.ndarray]      # (T,) sub-satellite latitude
    ground_lon: dict[str, np.ndarray]      # (T,) sub-satellite longitude
    sat_alt_km: dict[str, np.ndarray]
    targets: list[dict]                    # {id, lat, lon, priority, sensor}
    ground_stations: list[dict]            # {id, lat, lon, name}
    opportunities: list[dict]              # {sat_id, target_id, request_id, start_i, end_i, mid_i, value, off_nadir}
    horizon_hours: float
    n_times: int = field(init=False)

    def __post_init__(self):
        self.n_times = len(self.times)


# Module-level cache (lru_cache needs a hashable key).
def _spec_key(spec: dict) -> tuple:
    return tuple(sorted((k, _hashable(v)) for k, v in spec.items()))


def _hashable(v):
    return tuple(v) if isinstance(v, (list, dict)) else v


def compute_scenario(spec: dict) -> ScenarioData:
    """Build + propagate the scenario for ``spec`` (cached)."""
    return _compute_cached(_spec_key(spec))


@lru_cache(maxsize=12)
def _compute_cached(spec_key: tuple) -> ScenarioData:
    spec = dict(spec_key)
    sensor = {"optical": SensorType.OPTICAL, "sar": SensorType.SAR,
              "any": SensorType.ANY}.get(str(spec["sensor"]), SensorType.OPTICAL)
    epoch = _epoch(spec)

    if str(spec["sensor"]) == "mixed":
        n = int(spec["num_satellites"])
        scenario = build_mixed_sensor_scenario(
            num_optical=max(1, n // 2), num_sar=max(1, n - n // 2),
            num_requests=int(spec["num_requests"]), num_clusters=int(spec["num_clusters"]),
            horizon_hours=float(spec["horizon_hours"]),
            cluster_spread_deg=float(spec["cluster_spread_deg"]),
            power_budget=float(spec["power_budget"]), memory_gb=float(spec["memory_gb"]),
            seed=int(spec["seed"]), epoch=epoch,
        )
    else:
        scenario = build_oversubscribed_scenario(
            num_satellites=int(spec["num_satellites"]), num_planes=int(spec["num_planes"]),
            num_requests=int(spec["num_requests"]), num_clusters=int(spec["num_clusters"]),
            horizon_hours=float(spec["horizon_hours"]), altitude_km=float(spec["altitude_km"]),
            inclination_deg=float(spec["inclination_deg"]), sensor=sensor,
            power_budget=float(spec["power_budget"]), memory_gb=float(spec["memory_gb"]),
            cluster_spread_deg=float(spec["cluster_spread_deg"]), seed=int(spec["seed"]),
            epoch=epoch,
        )

    cfg = PipelineConfig()
    cfg.access.time_step_s = float(spec["time_step_s"])
    cfg.access.max_opportunities_per_request = int(spec["max_opps_per_request"])

    prop = Propagator(scenario.constellation)
    eph = prop.propagate_grid(scenario.horizon_start, scenario.horizon_end,
                              cfg.access.time_step_s)

    # Sub-satellite ground tracks.
    ground_lat, ground_lon, sat_alt = {}, {}, {}
    for sat in scenario.constellation.satellites:
        pos = eph.pos_ecef[sat.id]
        lat = np.empty(len(pos)); lon = np.empty(len(pos)); alt = np.empty(len(pos))
        for i, p in enumerate(pos):
            if not np.all(np.isfinite(p)):
                lat[i] = lon[i] = alt[i] = np.nan
                continue
            la, lo, al = geometry.ecef_to_geodetic(p)
            lat[i], lon[i], alt[i] = la, lo, al / 1000.0
        ground_lat[sat.id] = lat
        ground_lon[sat.id] = lon
        sat_alt[sat.id] = alt

    # Opportunities, with times snapped to grid indices for fast animation.
    opps = build_opportunities(scenario, eph, cfg.access, prop=prop)
    t0 = eph.times[0]
    step = cfg.access.time_step_s

    def idx(t):
        return int(np.clip(round((t - t0).total_seconds() / step), 0, len(eph.times) - 1))

    opp_records = [
        dict(sat_id=o.sat_id, target_id=o.target_id, request_id=o.request_id,
             start_i=idx(o.start), end_i=idx(o.end), mid_i=idx(o.mid_time),
             value=round(o.value, 3), off_nadir=round(o.off_nadir_deg, 1))
        for o in opps
    ]

    req_by_target = {r.target.id: r for r in scenario.requests}
    targets = [
        dict(id=r.target.id, lat=r.target.lat_deg, lon=r.target.lon_deg,
             priority=r.priority, sensor=r.required_sensor.value)
        for r in scenario.requests
    ]
    gss = [dict(id=g.id, lat=g.lat_deg, lon=g.lon_deg, name=g.name)
           for g in scenario.constellation.ground_stations]

    return ScenarioData(
        spec=spec,
        times=list(eph.times),
        time_labels=[t.strftime("%H:%M:%S") for t in eph.times],
        sat_ids=[s.id for s in scenario.constellation.satellites],
        sat_sensor={s.id: s.sensor.value for s in scenario.constellation.satellites},
        ground_lat=ground_lat, ground_lon=ground_lon, sat_alt_km=sat_alt,
        targets=targets, ground_stations=gss, opportunities=opp_records,
        horizon_hours=float(spec["horizon_hours"]),
    )


# --------------------------------------------------------------------------- #
# Scheduling (on demand)
# --------------------------------------------------------------------------- #
@dataclass
class ScheduleSummary:
    method: str
    total_value: float
    num_scheduled: int
    num_served: int
    num_requests: int
    optimal: bool
    gain_vs_heuristic_pct: float
    observations: list[dict]               # {sat_id, target_id, start_i, end_i, value}
    solve_time_s: float


def run_schedule(spec: dict, method: str = "hybrid") -> ScheduleSummary:
    """Run the scheduler for ``spec`` and summarise the plan for the views."""
    data = compute_scenario(spec)
    sensor = {"optical": SensorType.OPTICAL, "sar": SensorType.SAR,
              "any": SensorType.ANY}.get(str(spec["sensor"]), SensorType.OPTICAL)
    epoch = _epoch(spec)

    if str(spec["sensor"]) == "mixed":
        n = int(spec["num_satellites"])
        scenario = build_mixed_sensor_scenario(
            num_optical=max(1, n // 2), num_sar=max(1, n - n // 2),
            num_requests=int(spec["num_requests"]), num_clusters=int(spec["num_clusters"]),
            horizon_hours=float(spec["horizon_hours"]),
            cluster_spread_deg=float(spec["cluster_spread_deg"]),
            power_budget=float(spec["power_budget"]), memory_gb=float(spec["memory_gb"]),
            seed=int(spec["seed"]), epoch=epoch)
    else:
        scenario = build_oversubscribed_scenario(
            num_satellites=int(spec["num_satellites"]), num_planes=int(spec["num_planes"]),
            num_requests=int(spec["num_requests"]), num_clusters=int(spec["num_clusters"]),
            horizon_hours=float(spec["horizon_hours"]), altitude_km=float(spec["altitude_km"]),
            inclination_deg=float(spec["inclination_deg"]), sensor=sensor,
            power_budget=float(spec["power_budget"]), memory_gb=float(spec["memory_gb"]),
            cluster_spread_deg=float(spec["cluster_spread_deg"]), seed=int(spec["seed"]),
            epoch=epoch)

    cfg = PipelineConfig()
    cfg.access.time_step_s = float(spec["time_step_s"])
    cfg.access.max_opportunities_per_request = int(spec["max_opps_per_request"])
    cfg.hybrid.quantum_timeout_s = 10.0

    sched = HybridScheduler(scenario, cfg)
    sched.prepare()
    res = sched.solve(method)
    gain = 0.0
    if method == "hybrid":
        heur = sched.solve("heuristic")
        if res.total_value:
            gain = 100.0 * (res.total_value - heur.total_value) / res.total_value

    t0 = sched.eph.times[0]
    step = cfg.access.time_step_s

    def idx(t):
        return int(np.clip(round((t - t0).total_seconds() / step), 0, len(sched.eph.times) - 1))

    obs = [dict(sat_id=o.sat_id, target_id=o.target_id, start_i=idx(o.start),
               end_i=idx(o.end), value=round(o.value, 3)) for o in res.observations]
    return ScheduleSummary(
        method=method, total_value=round(res.total_value, 2), num_scheduled=res.num_scheduled,
        num_served=res.num_requests_served, num_requests=len(scenario.requests),
        optimal=res.optimal, gain_vs_heuristic_pct=round(gain, 1),
        observations=obs, solve_time_s=round(res.total_time_s, 2),
    )
