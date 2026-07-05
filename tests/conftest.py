"""Shared test fixtures and helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from nexorion.model import Constellation, Satellite, SensorType
from nexorion.orbital.access import Opportunity
from nexorion.orbital import tle

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_satellite(sat_id: str, **kw) -> Satellite:
    """A Satellite with valid (ISS) TLE lines; physical knobs overridable."""
    l1, l2 = tle.ISS_TLE
    return Satellite(id=sat_id, tle_line1=l1, tle_line2=l2, sensor=SensorType.OPTICAL, **kw)


def toy_opportunity(oid, sat_id, req_id, start_s, dur_s=10.0, value=1.0,
                    pointing=(1.0, 0.0, 0.0)) -> Opportunity:
    """A synthetic opportunity with controllable timing / pointing / value."""
    start = T0 + timedelta(seconds=start_s)
    end = start + timedelta(seconds=dur_s)
    return Opportunity(
        id=oid, sat_id=sat_id, request_id=req_id, target_id="TGT-" + req_id,
        start=start, end=end, mid_time=start + timedelta(seconds=dur_s / 2),
        duration_s=dur_s, value=value, quality=1.0, data_volume_gb=1.0,
        off_nadir_deg=0.0, sun_elevation_deg=30.0,
        pointing=np.asarray(pointing, dtype=float),
        sat_pos=np.array([7000.0, 0.0, 0.0]),
    )
