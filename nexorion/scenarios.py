"""Scenario factory.

Builds representative tasking scenarios - Walker-delta constellations, ground
targets, prioritised tasking requests, and a downlink ground-station network -
at the constellation sizes the white paper benchmarks against (10/50/100/200).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from .model import (
    Constellation,
    GroundStation,
    GroundTarget,
    Scenario,
    SensorType,
    TaskingRequest,
)
from .orbital import tle

# A small global downlink network (high-latitude + equatorial stations).
DEFAULT_GROUND_STATIONS = [
    GroundStation("GS-SVALBARD", 78.23, 15.40, name="Svalbard"),
    GroundStation("GS-FAIRBANKS", 64.80, -147.88, name="Fairbanks"),
    GroundStation("GS-AWARUA", -46.53, 168.38, name="Awarua"),
    GroundStation("GS-PUNTA", -53.16, -70.92, name="Punta Arenas"),
    GroundStation("GS-SINGAPORE", 1.35, 103.82, name="Singapore"),
]

# Priority tiers and the probability weights used when sampling requests.
_PRIORITY_WEIGHTS = {1: 0.30, 2: 0.25, 3: 0.20, 4: 0.15, 5: 0.10}


def make_ground_targets(
    n: int, seed: int = 0, lat_band_deg: float = 55.0
) -> list[GroundTarget]:
    """Generate ``n`` ground targets within +/- ``lat_band_deg`` latitude.

    Latitudes are area-weighted (``arcsin`` sampling) so the distribution is
    uniform over the sphere's surface rather than clustered at the poles.
    """
    rng = np.random.default_rng(seed)
    sin_band = np.sin(np.deg2rad(lat_band_deg))
    lats = np.rad2deg(np.arcsin(rng.uniform(-sin_band, sin_band, size=n)))
    lons = rng.uniform(-180.0, 180.0, size=n)
    return [
        GroundTarget(id=f"TGT-{i:04d}", lat_deg=float(lats[i]), lon_deg=float(lons[i]),
                     name=f"Target {i}")
        for i in range(n)
    ]


def make_clustered_targets(
    n: int, num_clusters: int, seed: int = 0, spread_deg: float = 3.0,
    lat_band_deg: float = 52.0,
) -> list[GroundTarget]:
    """Generate ``n`` targets gathered into ``num_clusters`` hotspots.

    Clustering models the real oversubscription pattern (many requests over the
    same regions / disaster zones / cities), which makes satellites compete for
    the same passes - the dense-conflict regime where exact optimisation beats
    greedy heuristics.
    """
    rng = np.random.default_rng(seed)
    sin_band = np.sin(np.deg2rad(lat_band_deg))
    c_lat = np.rad2deg(np.arcsin(rng.uniform(-sin_band, sin_band, size=num_clusters)))
    c_lon = rng.uniform(-180.0, 180.0, size=num_clusters)
    targets = []
    for i in range(n):
        c = i % num_clusters
        lat = float(np.clip(c_lat[c] + rng.normal(0, spread_deg), -60, 60))
        lon = float(c_lon[c] + rng.normal(0, spread_deg))
        targets.append(GroundTarget(id=f"TGT-{i:04d}", lat_deg=lat, lon_deg=lon,
                                    name=f"Target {i} (cluster {c})"))
    return targets


def make_requests(
    targets: list[GroundTarget],
    seed: int = 0,
    sensor: SensorType = SensorType.ANY,
    horizon_start: datetime | None = None,
    horizon_end: datetime | None = None,
) -> list[TaskingRequest]:
    """One prioritised tasking request per target."""
    rng = np.random.default_rng(seed + 1)
    priorities = list(_PRIORITY_WEIGHTS)
    weights = np.array(list(_PRIORITY_WEIGHTS.values()))
    weights = weights / weights.sum()
    reqs = []
    for i, tgt in enumerate(targets):
        prio = int(rng.choice(priorities, p=weights))
        reqs.append(
            TaskingRequest(
                id=f"REQ-{i:04d}",
                target=tgt,
                priority=prio,
                required_sensor=sensor,
                image_duration_s=float(rng.choice([8.0, 12.0, 16.0])),
                data_volume_gb=float(rng.choice([1.0, 1.5, 2.0, 3.0])),
                earliest=horizon_start,
                latest=horizon_end,
            )
        )
    return reqs


def build_demo_scenario(
    num_satellites: int = 24,
    num_planes: int = 4,
    num_requests: int = 40,
    horizon_hours: float = 3.0,
    altitude_km: float = 550.0,
    inclination_deg: float = 53.0,
    sensor: SensorType = SensorType.OPTICAL,
    seed: int = 0,
    epoch: datetime | None = None,
    name: str | None = None,
) -> Scenario:
    """Construct a complete, ready-to-schedule demo scenario."""
    if epoch is None:
        epoch = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    horizon_start = epoch
    horizon_end = epoch + timedelta(hours=horizon_hours)

    sats = tle.walker_delta(
        num_satellites=num_satellites,
        num_planes=num_planes,
        inclination_deg=inclination_deg,
        altitude_km=altitude_km,
        epoch=epoch,
        sensor=sensor,
    )
    constellation = Constellation(
        satellites=sats, ground_stations=list(DEFAULT_GROUND_STATIONS)
    )
    targets = make_ground_targets(num_requests, seed=seed)
    requests = make_requests(
        targets, seed=seed, sensor=SensorType.ANY,
        horizon_start=horizon_start, horizon_end=horizon_end,
    )

    return Scenario(
        name=name or f"demo-{num_satellites}sat-{num_requests}req",
        constellation=constellation,
        requests=requests,
        horizon_start=horizon_start,
        horizon_end=horizon_end,
    )


def build_oversubscribed_scenario(
    num_satellites: int = 50,
    num_planes: int = 5,
    num_requests: int = 300,
    num_clusters: int = 8,
    horizon_hours: float = 6.0,
    altitude_km: float = 550.0,
    inclination_deg: float = 53.0,
    sensor: SensorType = SensorType.OPTICAL,
    image_duration_s: float = 16.0,
    data_volume_gb: float = 2.0,
    power_budget: float = 24.0,
    power_per_image: float = 4.0,
    memory_gb: float = 12.0,
    cluster_spread_deg: float = 3.0,
    seed: int = 0,
    epoch: datetime | None = None,
    name: str | None = None,
) -> Scenario:
    """An oversubscribed scenario: clustered demand and binding satellite budgets.

    This is the regime the white paper targets - more demand than capacity, so
    the scheduler must make genuine value trade-offs and greedy heuristics leave
    measurable value uncaptured.  Per-satellite power and memory budgets are set
    tight so the knapsack constraints bind.  Tighter ``cluster_spread_deg`` and
    fewer ``num_clusters`` concentrate demand, raising conflict density (and the
    heuristic's optimality gap).
    """
    if epoch is None:
        epoch = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    horizon_start = epoch
    horizon_end = epoch + timedelta(hours=horizon_hours)

    sats = tle.walker_delta(
        num_satellites=num_satellites, num_planes=num_planes,
        inclination_deg=inclination_deg, altitude_km=altitude_km,
        epoch=epoch, sensor=sensor,
    )
    for s in sats:
        s.power_budget = power_budget
        s.power_per_image = power_per_image
        s.memory_gb = memory_gb
    constellation = Constellation(satellites=sats, ground_stations=list(DEFAULT_GROUND_STATIONS))

    targets = make_clustered_targets(num_requests, num_clusters, seed=seed,
                                     spread_deg=cluster_spread_deg)
    rng = np.random.default_rng(seed + 1)
    priorities = list(_PRIORITY_WEIGHTS)
    weights = np.array(list(_PRIORITY_WEIGHTS.values()))
    weights = weights / weights.sum()
    requests = [
        TaskingRequest(
            id=f"REQ-{i:04d}", target=targets[i],
            priority=int(rng.choice(priorities, p=weights)),
            required_sensor=SensorType.ANY,
            image_duration_s=image_duration_s, data_volume_gb=data_volume_gb,
            earliest=horizon_start, latest=horizon_end,
        )
        for i in range(num_requests)
    ]
    return Scenario(
        name=name or f"oversub-{num_satellites}sat-{num_requests}req",
        constellation=constellation, requests=requests,
        horizon_start=horizon_start, horizon_end=horizon_end,
    )


def build_mixed_sensor_scenario(
    num_optical: int = 18,
    num_sar: int = 12,
    num_requests: int = 160,
    num_clusters: int = 5,
    horizon_hours: float = 6.0,
    optical_altitude_km: float = 550.0,
    sar_altitude_km: float = 620.0,
    optical_incl_deg: float = 53.0,
    sar_incl_deg: float = 97.4,            # SAR fleets often fly sun-synchronous
    frac_optical_requests: float = 0.4,
    frac_sar_requests: float = 0.3,        # remainder accept either sensor
    cluster_spread_deg: float = 3.0,
    power_budget: float = 24.0,
    memory_gb: float = 14.0,
    seed: int = 0,
    epoch: datetime | None = None,
    name: str | None = None,
) -> Scenario:
    """A heterogeneous constellation: optical + SAR shells, sensor-typed requests.

    SAR (synthetic-aperture radar) satellites carry their own illumination, so
    they can image through eclipse and cloud; optical satellites need a sunlit
    target.  Requests are typed OPTICAL / SAR / ANY, and the scheduler routes
    each to a compatible payload - SAR-only tasks are serviceable at night,
    optical-only tasks are not.  Models the Planet (optical) + ICEYE/Capella
    (SAR) interoperability picture in the white paper.
    """
    if epoch is None:
        epoch = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    horizon_start = epoch
    horizon_end = epoch + timedelta(hours=horizon_hours)

    optical = tle.walker_delta(
        num_satellites=num_optical, num_planes=max(1, round(num_optical ** 0.5)),
        inclination_deg=optical_incl_deg, altitude_km=optical_altitude_km,
        epoch=epoch, sensor=SensorType.OPTICAL,
        name_prefix="OPT", catalog_base=80000,
    )
    sar = tle.walker_delta(
        num_satellites=num_sar, num_planes=max(1, round(num_sar ** 0.5)),
        inclination_deg=sar_incl_deg, altitude_km=sar_altitude_km,
        epoch=epoch, sensor=SensorType.SAR,
        name_prefix="SAR", catalog_base=90000,
    )
    for s in optical + sar:
        s.power_budget = power_budget
        s.memory_gb = memory_gb
    constellation = Constellation(satellites=optical + sar,
                                  ground_stations=list(DEFAULT_GROUND_STATIONS))

    targets = make_clustered_targets(num_requests, num_clusters, seed=seed,
                                     spread_deg=cluster_spread_deg)
    rng = np.random.default_rng(seed + 1)
    priorities = list(_PRIORITY_WEIGHTS)
    weights = np.array(list(_PRIORITY_WEIGHTS.values()))
    weights = weights / weights.sum()
    requests = []
    for i in range(num_requests):
        u = rng.random()
        if u < frac_optical_requests:
            sensor = SensorType.OPTICAL
        elif u < frac_optical_requests + frac_sar_requests:
            sensor = SensorType.SAR
        else:
            sensor = SensorType.ANY
        requests.append(TaskingRequest(
            id=f"REQ-{i:04d}", target=targets[i],
            priority=int(rng.choice(priorities, p=weights)),
            required_sensor=sensor, image_duration_s=14.0, data_volume_gb=2.0,
            earliest=horizon_start, latest=horizon_end,
        ))
    return Scenario(
        name=name or f"mixed-{num_optical}opt-{num_sar}sar-{num_requests}req",
        constellation=constellation, requests=requests,
        horizon_start=horizon_start, horizon_end=horizon_end,
    )
