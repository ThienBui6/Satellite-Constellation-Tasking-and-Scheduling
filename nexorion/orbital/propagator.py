"""SGP4 propagation layer.

Wraps the ``sgp4`` C-accelerated propagator and produces ECEF ephemerides on a
time grid (vectorised across the whole grid per satellite), plus single-epoch
queries used by the access-window edge refinement.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from sgp4.api import Satrec

from ..model import Constellation, Satellite
from . import geometry


@dataclass
class EphemerisCache:
    """A propagated time grid shared by every visibility computation.

    Attributes
    ----------
    times:     list of UTC datetimes, length T
    jd, fr:    split Julian dates, shape (T,)
    gmst:      Greenwich sidereal angle per epoch, shape (T,)
    sun_ecef:  Sun position in ECEF per epoch, shape (T, 3)
    pos_ecef:  per-satellite ECEF positions, {sat_id: (T, 3) array}
    eclipse:   per-satellite eclipse fraction, {sat_id: (T,) array}
    """

    times: list[datetime]
    jd: np.ndarray
    fr: np.ndarray
    gmst: np.ndarray
    sun_ecef: np.ndarray
    pos_ecef: dict[str, np.ndarray]
    eclipse: dict[str, np.ndarray]
    step_s: float

    def __len__(self) -> int:
        return len(self.times)


class Propagator:
    """Propagate a constellation and answer position queries."""

    def __init__(self, constellation: Constellation):
        self.constellation = constellation
        self._satrec: dict[str, Satrec] = {}
        for sat in constellation.satellites:
            self._satrec[sat.id] = Satrec.twoline2rv(sat.tle_line1, sat.tle_line2)

    # ------------------------------------------------------------------ #
    # Grid propagation
    # ------------------------------------------------------------------ #
    def propagate_grid(
        self, start: datetime, end: datetime, step_s: float
    ) -> EphemerisCache:
        """Propagate every satellite over ``[start, end]`` at ``step_s`` spacing."""
        from .eclipse import sun_position_eci, in_eclipse

        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)

        n = int(np.floor((end - start).total_seconds() / step_s)) + 1
        times = [start + timedelta(seconds=i * step_s) for i in range(n)]

        jd = np.empty(n)
        fr = np.empty(n)
        for i, t in enumerate(times):
            jd[i], fr[i] = geometry.datetime_to_jd(t)
        gmst = np.array([geometry.gmst_rad(jd[i], fr[i]) for i in range(n)])

        # Sun in ECEF per epoch (for target-illumination tests downstream).
        sun_eci = np.array([sun_position_eci(t) for t in times])
        sun_ecef = np.empty_like(sun_eci)
        for i in range(n):
            sun_ecef[i] = geometry.teme_to_ecef(sun_eci[i], gmst[i])

        pos_ecef: dict[str, np.ndarray] = {}
        eclipse: dict[str, np.ndarray] = {}
        for sat in self.constellation.satellites:
            satrec = self._satrec[sat.id]
            err, r_teme, _v = satrec.sgp4_array(jd, fr)  # r_teme: (n, 3) km TEME
            r_ecef = np.empty_like(r_teme)
            for i in range(n):
                r_ecef[i] = geometry.teme_to_ecef(r_teme[i], gmst[i])
            # Mark propagation failures (decay etc.) as NaN so they never appear
            # as access opportunities.
            bad = err != 0
            if np.any(bad):
                r_ecef[bad] = np.nan
            pos_ecef[sat.id] = r_ecef
            eclipse[sat.id] = np.asarray(in_eclipse(r_teme, sun_eci))

        return EphemerisCache(
            times=times,
            jd=jd,
            fr=fr,
            gmst=gmst,
            sun_ecef=sun_ecef,
            pos_ecef=pos_ecef,
            eclipse=eclipse,
            step_s=step_s,
        )

    # ------------------------------------------------------------------ #
    # Single-epoch query (used for window-edge refinement)
    # ------------------------------------------------------------------ #
    def position_ecef_at(self, sat_id: str, dt: datetime) -> np.ndarray:
        """ECEF position (km) of one satellite at one instant."""
        jd, fr = geometry.datetime_to_jd(dt)
        err, r_teme, _v = self._satrec[sat_id].sgp4(jd, fr)
        if err != 0:
            return np.full(3, np.nan)
        gmst = geometry.gmst_rad(jd, fr)
        return geometry.teme_to_ecef(np.asarray(r_teme), gmst)
