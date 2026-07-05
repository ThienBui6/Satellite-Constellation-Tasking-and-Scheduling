"""Access-window computation and schedulable-opportunity construction.

An *access window* is a contiguous interval during which a satellite can see a
target above the elevation mask and within its agile field of regard.  An
*opportunity* is the schedulable atom the optimiser reasons about: a single
candidate observation (one satellite imaging one request at one pass), carrying
the geometry needed to build slew/eclipse/value terms downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from ..config import AccessConfig, DEG
from ..model import Satellite, TaskingRequest, Scenario, SensorType
from .propagator import Propagator, EphemerisCache
from . import geometry
from .eclipse import sun_elevation_deg


@dataclass
class AccessWindow:
    """A visibility interval of one satellite over one target."""

    sat_id: str
    target_id: str
    start: datetime
    end: datetime
    peak_time: datetime
    peak_elevation_deg: float
    peak_off_nadir_deg: float
    sun_elevation_deg: float

    @property
    def duration_s(self) -> float:
        return (self.end - self.start).total_seconds()


@dataclass
class Opportunity:
    """A single candidate observation - the binary decision atom.

    ``pointing`` is the ECEF satellite->target unit vector at ``mid_time`` and
    ``sat_pos`` the satellite ECEF position there; together they let the
    scheduler compute the slew angle between any two observations on the same
    satellite.
    """

    id: int
    sat_id: str
    request_id: str
    target_id: str
    start: datetime
    end: datetime
    mid_time: datetime
    duration_s: float
    value: float                  # request value x geometric quality
    quality: float                # in (0, 1]
    data_volume_gb: float
    off_nadir_deg: float
    sun_elevation_deg: float
    pointing: np.ndarray = field(repr=False)
    sat_pos: np.ndarray = field(repr=False)


# --------------------------------------------------------------------------- #
# Access windows
# --------------------------------------------------------------------------- #
def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start_idx, end_idx_inclusive) runs of True in a boolean array."""
    runs = []
    in_run = False
    s = 0
    for i, v in enumerate(mask):
        if v and not in_run:
            in_run, s = True, i
        elif not v and in_run:
            in_run = False
            runs.append((s, i - 1))
    if in_run:
        runs.append((s, len(mask) - 1))
    return runs


def _refine_edge(
    prop: Propagator,
    sat_id: str,
    site_ecef: np.ndarray,
    basis: np.ndarray,
    t_in: datetime,
    t_out: datetime,
    min_elev_rad: float,
    tol_s: float,
) -> datetime:
    """Bisection refine of the instant elevation crosses the mask between two epochs."""
    for _ in range(20):
        if (t_out - t_in).total_seconds() <= tol_s:
            break
        mid = t_in + (t_out - t_in) / 2
        pos = prop.position_ecef_at(sat_id, mid)
        if np.any(np.isnan(pos)):
            break
        elev, _, _ = geometry.elevation_azimuth_range(pos, site_ecef, basis)
        if elev >= min_elev_rad:
            t_in = mid
        else:
            t_out = mid
    return t_in


def compute_access_windows(
    eph: EphemerisCache,
    sat: Satellite,
    target,
    config: AccessConfig,
    prop: Propagator | None = None,
    t_lo: datetime | None = None,
    t_hi: datetime | None = None,
) -> list[AccessWindow]:
    """Find every access window of ``sat`` over ``target`` within [t_lo, t_hi]."""
    site_ecef = geometry.geodetic_to_ecef(target.lat_deg, target.lon_deg, target.alt_m)
    basis = geometry.enu_basis(target.lat_deg, target.lon_deg)
    pos = eph.pos_ecef[sat.id]  # (T, 3)

    elev, _az, _rng = geometry.elevation_azimuth_range(pos, site_ecef, basis)
    off_nadir = geometry.off_nadir_angle(pos, site_ecef)

    min_elev = config.min_elevation_deg * DEG
    max_off = config.max_off_nadir_deg * DEG
    visible = (elev >= min_elev) & (off_nadir <= max_off) & np.isfinite(elev)

    times = eph.times
    windows: list[AccessWindow] = []
    for s, e in _contiguous_runs(visible):
        # Peak elevation sample inside the run.
        seg = elev[s : e + 1]
        peak_i = s + int(np.argmax(seg))
        peak_time = times[peak_i]

        start_t, end_t = times[s], times[e]
        if prop is not None:
            if s > 0:
                start_t = _refine_edge(
                    prop, sat.id, site_ecef, basis, times[s], times[s - 1],
                    min_elev, config.refine_step_s,
                )
            if e < len(times) - 1:
                end_t = _refine_edge(
                    prop, sat.id, site_ecef, basis, times[e], times[e + 1],
                    min_elev, config.refine_step_s,
                )

        if t_lo is not None and end_t < t_lo:
            continue
        if t_hi is not None and start_t > t_hi:
            continue

        windows.append(
            AccessWindow(
                sat_id=sat.id,
                target_id=target.id,
                start=start_t,
                end=end_t,
                peak_time=peak_time,
                peak_elevation_deg=float(np.rad2deg(elev[peak_i])),
                peak_off_nadir_deg=float(np.rad2deg(off_nadir[peak_i])),
                sun_elevation_deg=sun_elevation_deg(eph.sun_ecef[peak_i], basis),
            )
        )
    return windows


# --------------------------------------------------------------------------- #
# Opportunities
# --------------------------------------------------------------------------- #
def _quality(peak_off_nadir_deg: float, peak_elev_deg: float) -> float:
    """Geometric imaging quality in (0, 1]: rewards low off-nadir / high elevation."""
    off = np.cos(peak_off_nadir_deg * DEG)
    elev = np.sin(peak_elev_deg * DEG)
    return float(np.clip(0.5 * off + 0.5 * elev, 0.25, 1.0))


def build_opportunities(
    scenario: Scenario,
    eph: EphemerisCache,
    config: AccessConfig,
    prop: Propagator | None = None,
    min_sun_elev_deg: float = 5.0,
) -> list[Opportunity]:
    """Build the full set of schedulable opportunities for a scenario.

    Applies sensor compatibility and the optical-illumination (eclipse) filter,
    and centres each observation on its window's peak-elevation instant.
    """
    # Pre-compute, per satellite, the unit sub-satellite direction over the grid
    # and an Earth-central-angle cull radius.  A LEO satellite can only see
    # targets whose central angle from its ground track is below the
    # horizon-limited maximum, so far (sat, target) pairs are skipped before the
    # expensive window search - the dominant cost as the constellation scales.
    sat_unit: dict[str, np.ndarray] = {}
    sat_cull_cos: dict[str, float] = {}
    for sat in scenario.constellation.satellites:
        pos = eph.pos_ecef[sat.id]
        r = np.linalg.norm(pos, axis=1)
        with np.errstate(invalid="ignore"):
            sat_unit[sat.id] = pos / r[:, None]
        h = float(np.nanmean(r)) - geometry.R_EARTH_KM
        lam_max = np.arccos(np.clip(geometry.R_EARTH_KM / (geometry.R_EARTH_KM + h), -1, 1))
        sat_cull_cos[sat.id] = float(np.cos(lam_max + np.deg2rad(6.0)))  # +6 deg margin

    opportunities: list[Opportunity] = []
    oid = 0
    for req in scenario.requests:
        t_lo = req.earliest or scenario.horizon_start
        t_hi = req.latest or scenario.horizon_end
        site_ecef0 = geometry.geodetic_to_ecef(
            req.target.lat_deg, req.target.lon_deg, req.target.alt_m
        )
        site_unit = site_ecef0 / np.linalg.norm(site_ecef0)
        for sat in scenario.constellation.satellites:
            if not sat.sensor.can_service(req.required_sensor):
                continue
            # Cheap geometric cull: closest grid approach beyond the cull radius?
            with np.errstate(invalid="ignore"):
                cos_ang = sat_unit[sat.id] @ site_unit
            if not np.nanmax(cos_ang) >= sat_cull_cos[sat.id]:
                continue
            windows = compute_access_windows(
                eph, sat, req.target, config, prop=prop, t_lo=t_lo, t_hi=t_hi
            )
            for w in windows:
                # Centre the dwell on peak elevation, clamped inside the window
                # and the request's time bounds.
                half = timedelta(seconds=req.image_duration_s / 2.0)
                mid = min(max(w.peak_time, t_lo + half), t_hi - half)
                obs_start = mid - half
                obs_end = mid + half
                if obs_start < w.start - timedelta(seconds=config.time_step_s):
                    continue
                if obs_end > w.end + timedelta(seconds=config.time_step_s):
                    continue

                # Optical payloads need an illuminated target.
                optical = sat.sensor is SensorType.OPTICAL or (
                    req.required_sensor is SensorType.OPTICAL
                )
                if optical and w.sun_elevation_deg < min_sun_elev_deg:
                    continue

                sat_pos = (
                    prop.position_ecef_at(sat.id, mid)
                    if prop is not None
                    else _interp_pos(eph, sat.id, mid)
                )
                site_ecef = geometry.geodetic_to_ecef(
                    req.target.lat_deg, req.target.lon_deg, req.target.alt_m
                )
                pointing = geometry.pointing_unit_vector(sat_pos, site_ecef)
                quality = _quality(w.peak_off_nadir_deg, w.peak_elevation_deg)

                opportunities.append(
                    Opportunity(
                        id=oid,
                        sat_id=sat.id,
                        request_id=req.id,
                        target_id=req.target.id,
                        start=obs_start,
                        end=obs_end,
                        mid_time=mid,
                        duration_s=req.image_duration_s,
                        value=req.effective_value() * quality,
                        quality=quality,
                        data_volume_gb=req.data_volume_gb,
                        off_nadir_deg=w.peak_off_nadir_deg,
                        sun_elevation_deg=w.sun_elevation_deg,
                        pointing=pointing,
                        sat_pos=sat_pos,
                    )
                )
                oid += 1

    cap = config.max_opportunities_per_request
    if cap and cap > 0:
        opportunities = _prune_per_request(opportunities, cap)
    return opportunities


def _prune_per_request(opps: list[Opportunity], cap: int) -> list[Opportunity]:
    """Keep only the ``cap`` highest-value opportunities for each request.

    Operationally, planners shortlist each target's best few viewing chances
    rather than every geometric possibility; this also keeps the conflict graph
    (and the MILP) bounded as the constellation scales.
    """
    from collections import defaultdict

    by_req: dict[str, list[Opportunity]] = defaultdict(list)
    for o in opps:
        by_req[o.request_id].append(o)
    kept: list[Opportunity] = []
    for group in by_req.values():
        group.sort(key=lambda o: o.value, reverse=True)
        kept.extend(group[:cap])
    kept.sort(key=lambda o: (o.sat_id, o.mid_time))
    for new_id, o in enumerate(kept):
        o.id = new_id
    return kept


def _interp_pos(eph: EphemerisCache, sat_id: str, t: datetime) -> np.ndarray:
    """Linear interpolation of a cached ECEF track at an arbitrary instant."""
    pos = eph.pos_ecef[sat_id]
    t0 = eph.times[0]
    frac = (t - t0).total_seconds() / eph.step_s
    i = int(np.clip(np.floor(frac), 0, len(eph.times) - 2))
    w = float(np.clip(frac - i, 0.0, 1.0))
    return (1.0 - w) * pos[i] + w * pos[i + 1]
