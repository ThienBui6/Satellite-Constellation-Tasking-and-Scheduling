"""Orbital-layer tests: TLE synthesis, propagation, geometry, eclipse, access."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
from sgp4.api import Satrec

from nexorion.config import R_EARTH_KM, AccessConfig
from nexorion.model import Constellation, GroundTarget
from nexorion.orbital import tle, geometry
from nexorion.orbital.propagator import Propagator
from nexorion.orbital.eclipse import sun_position_eci, in_eclipse
from nexorion.orbital.access import compute_access_windows


def test_tle_roundtrip_parses_and_preserves_elements():
    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
    mm = tle.mean_motion_rev_per_day(550.0)
    l1, l2 = tle.format_tle(80000, epoch, inclination_deg=53.0, raan_deg=123.4,
                            eccentricity=1e-4, arg_perigee_deg=0.0,
                            mean_anomaly_deg=45.0, mean_motion_rev_day=mm)
    assert len(l1) == 69 and len(l2) == 69
    sat = Satrec.twoline2rv(l1, l2)            # must parse without error
    assert abs(np.degrees(sat.inclo) - 53.0) < 1e-2
    assert abs(np.degrees(sat.nodeo) - 123.4) < 1e-2


def test_walker_delta_size_and_altitude():
    sats = tle.walker_delta(12, 3, altitude_km=550.0)
    assert len(sats) == 12
    con = Constellation(sats)
    prop = Propagator(con)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    eph = prop.propagate_grid(start, start + timedelta(minutes=30), 60.0)
    r = eph.pos_ecef[sats[0].id]
    alt = np.linalg.norm(r, axis=1) - R_EARTH_KM
    assert 450 < np.nanmean(alt) < 650          # near the 550 km design altitude


def test_geodetic_roundtrip():
    for lat, lon, alt in [(51.5, -0.13, 0.0), (-33.9, 18.4, 100.0), (0.0, 179.0, 0.0)]:
        ecef = geometry.geodetic_to_ecef(lat, lon, alt)
        lat2, lon2, alt2 = geometry.ecef_to_geodetic(ecef)
        assert abs(lat - lat2) < 1e-6
        assert abs(((lon - lon2 + 180) % 360) - 180) < 1e-6
        assert abs(alt - alt2) < 1e-3


def test_eclipse_fraction_in_unit_interval():
    t = datetime(2026, 3, 21, 12, 0, tzinfo=timezone.utc)
    sun = sun_position_eci(t)
    assert abs(np.linalg.norm(sun) / 149_597_870.7 - 1.0) < 0.05   # ~1 AU
    # Daylit point (toward the sun) is never eclipsed; anti-sun deep point is.
    day = sun / np.linalg.norm(sun) * (R_EARTH_KM + 500)
    night = -sun / np.linalg.norm(sun) * (R_EARTH_KM + 500)
    assert in_eclipse(day, sun) == 0.0
    assert in_eclipse(night, sun) > 0.5


def test_access_windows_for_overflying_satellite():
    # A satellite must, over a day, produce some access to a mid-latitude target.
    sats = tle.walker_delta(8, 2, inclination_deg=53.0, altitude_km=550.0)
    con = Constellation(sats)
    prop = Propagator(con)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    eph = prop.propagate_grid(start, start + timedelta(hours=6), 30.0)
    target = GroundTarget("T", lat_deg=40.0, lon_deg=0.0)
    total = 0
    for s in sats:
        total += len(compute_access_windows(eph, s, target, AccessConfig(), prop=prop))
    assert total >= 1
