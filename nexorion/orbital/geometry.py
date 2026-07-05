"""Coordinate transforms and pointing geometry.

Frames used:
    TEME  - True Equator Mean Equinox, the native output frame of SGP4.
    ECEF  - Earth-Centred Earth-Fixed (we approximate ITRF by a pure GMST
            rotation about +Z; polar motion and nutation are neglected, which
            is well within the fidelity required for visibility geometry).
    ENU   - local East-North-Up topocentric frame at a ground site.

Distances are kilometres, angles radians, unless a name says otherwise.
All vectorised helpers accept either a single (3,) vector or an (N, 3) array.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from ..config import R_EARTH_KM, EARTH_FLATTENING, DEG, J2000_JD


# --------------------------------------------------------------------------- #
# Time
# --------------------------------------------------------------------------- #
def datetime_to_jd(dt: datetime) -> tuple[float, float]:
    """Return (jd, fr) split Julian date for a UTC ``datetime``.

    The split form (integer-ish day + fractional remainder) is what SGP4 wants
    and preserves precision over long propagation spans.
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    # Fliegel-Van Flandern algorithm for the integer Julian day number.
    a = (14 - dt.month) // 12
    y = dt.year + 4800 - a
    m = dt.month + 12 * a - 3
    jdn = (
        dt.day
        + (153 * m + 2) // 5
        + 365 * y
        + y // 4
        - y // 100
        + y // 400
        - 32045
    )
    jd = jdn - 0.5  # Julian *days* start at noon; civil day starts at midnight
    seconds = dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond * 1e-6
    fr = seconds / 86400.0
    return float(jd), float(fr)


def gmst_rad(jd: float, fr: float) -> float:
    """Greenwich Mean Sidereal Time in radians (IAU-82 / Vallado polynomial)."""
    d = (jd - J2000_JD) + fr  # days since J2000.0 (UT1 ~ UTC at this fidelity)
    t = d / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * d
        + 0.000387933 * t * t
        - (t * t * t) / 38_710_000.0
    )
    return np.deg2rad(gmst_deg % 360.0)


# --------------------------------------------------------------------------- #
# Frame transforms
# --------------------------------------------------------------------------- #
def teme_to_ecef(r_teme: np.ndarray, gmst: float) -> np.ndarray:
    """Rotate TEME position(s) into ECEF by the GMST angle about +Z."""
    c, s = np.cos(gmst), np.sin(gmst)
    r = np.asarray(r_teme, dtype=float)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    out = np.empty_like(r)
    out[..., 0] = c * x + s * y
    out[..., 1] = -s * x + c * y
    out[..., 2] = z
    return out


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    """WGS-84 geodetic coordinates -> ECEF position vector (km)."""
    lat, lon = lat_deg * DEG, lon_deg * DEG
    h = alt_m / 1000.0
    e2 = EARTH_FLATTENING * (2.0 - EARTH_FLATTENING)
    sin_lat = np.sin(lat)
    n = R_EARTH_KM / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - e2) + h) * sin_lat
    return np.array([x, y, z], dtype=float)


def ecef_to_geodetic(r_ecef: np.ndarray) -> tuple[float, float, float]:
    """ECEF position (km) -> (lat_deg, lon_deg, alt_m). Bowring's method."""
    x, y, z = float(r_ecef[0]), float(r_ecef[1]), float(r_ecef[2])
    a = R_EARTH_KM
    e2 = EARTH_FLATTENING * (2.0 - EARTH_FLATTENING)
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - e2))
    for _ in range(6):  # converges in 2-3, 6 is comfortable margin
        sin_lat = np.sin(lat)
        n = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
        alt = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - e2 * n / (n + alt)))
    return np.rad2deg(lat), np.rad2deg(lon), alt * 1000.0


# --------------------------------------------------------------------------- #
# Topocentric look angles
# --------------------------------------------------------------------------- #
def enu_basis(lat_deg: float, lon_deg: float) -> np.ndarray:
    """Return the 3x3 ECEF->ENU rotation matrix rows (e, n, u) at a site."""
    lat, lon = lat_deg * DEG, lon_deg * DEG
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    east = np.array([-so, co, 0.0])
    north = np.array([-sl * co, -sl * so, cl])
    up = np.array([cl * co, cl * so, sl])
    return np.vstack([east, north, up])


def elevation_azimuth_range(
    sat_ecef: np.ndarray, site_ecef: np.ndarray, basis: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Topocentric elevation, azimuth (rad) and slant range (km) of a satellite.

    ``sat_ecef`` may be (3,) or (N, 3); ``basis`` is the site's ENU matrix.
    """
    rel = np.asarray(sat_ecef, dtype=float) - np.asarray(site_ecef, dtype=float)
    enu = rel @ basis.T  # project onto (east, north, up)
    east, north, up = enu[..., 0], enu[..., 1], enu[..., 2]
    horiz = np.hypot(east, north)
    elevation = np.arctan2(up, horiz)
    azimuth = np.mod(np.arctan2(east, north), 2.0 * np.pi)
    rng = np.linalg.norm(rel, axis=-1)
    return elevation, azimuth, rng


# --------------------------------------------------------------------------- #
# Pointing / slew geometry
# --------------------------------------------------------------------------- #
def off_nadir_angle(sat_ecef: np.ndarray, target_ecef: np.ndarray) -> np.ndarray:
    """Angle (rad) between nadir and the satellite->target line of sight."""
    sat = np.asarray(sat_ecef, dtype=float)
    nadir = -sat / np.linalg.norm(sat, axis=-1, keepdims=True)
    los = np.asarray(target_ecef, dtype=float) - sat
    los = los / np.linalg.norm(los, axis=-1, keepdims=True)
    cos_a = np.clip(np.sum(nadir * los, axis=-1), -1.0, 1.0)
    return np.arccos(cos_a)


def angular_separation(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle (rad) between two vectors."""
    a = np.asarray(v1, dtype=float)
    b = np.asarray(v2, dtype=float)
    cos_a = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def pointing_unit_vector(sat_ecef: np.ndarray, target_ecef: np.ndarray) -> np.ndarray:
    """Unit line-of-sight vector from satellite to target (ECEF)."""
    los = np.asarray(target_ecef, dtype=float) - np.asarray(sat_ecef, dtype=float)
    return los / np.linalg.norm(los)
