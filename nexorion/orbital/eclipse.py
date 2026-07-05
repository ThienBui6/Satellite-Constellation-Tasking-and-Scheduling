"""Solar ephemeris, satellite eclipse, and ground-target illumination.

Two illumination questions matter for tasking:

* Is the *ground target* sunlit?  Optical payloads can only image an
  illuminated target, so this gates optical opportunities (the white-paper
  "eclipse periods" constraint).
* Is the *satellite* in eclipse?  This drives the on-board power budget and is
  irrelevant to SAR payloads, which illuminate their own scene.

The Sun position uses Vallado's low-precision analytic series (accurate to a
few arc-minutes), which is far more than enough for both tests.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from ..config import R_EARTH_KM, R_SUN_KM, AU_KM, DEG
from . import geometry


def sun_position_eci(dt: datetime) -> np.ndarray:
    """Geocentric Sun position vector (km) in an inertial frame ~ TEME."""
    jd, fr = geometry.datetime_to_jd(dt)
    t = ((jd - 2_451_545.0) + fr) / 36525.0
    mean_long = np.deg2rad((280.460 + 36000.771 * t) % 360.0)
    mean_anom = np.deg2rad((357.5291092 + 35999.05034 * t) % 360.0)
    ecl_long = mean_long + np.deg2rad(
        1.914666471 * np.sin(mean_anom) + 0.019994643 * np.sin(2.0 * mean_anom)
    )
    obliquity = np.deg2rad(23.439291 - 0.0130042 * t)
    r_au = (
        1.000140612
        - 0.016708617 * np.cos(mean_anom)
        - 0.000139589 * np.cos(2.0 * mean_anom)
    )
    r_km = r_au * AU_KM
    return np.array(
        [
            r_km * np.cos(ecl_long),
            r_km * np.cos(obliquity) * np.sin(ecl_long),
            r_km * np.sin(obliquity) * np.sin(ecl_long),
        ],
        dtype=float,
    )


def in_eclipse(sat_eci: np.ndarray, sun_eci: np.ndarray) -> np.ndarray:
    """Conical-shadow eclipse fraction in [0, 1].

    0 = fully sunlit, 1 = total umbra, intermediate = penumbra.  Works on a
    single (3,) state or a batch (N, 3); returns a scalar or (N,) array.
    """
    sat = np.asarray(sat_eci, dtype=float)
    sun = np.asarray(sun_eci, dtype=float)
    sun_dir = sun / np.linalg.norm(sun, axis=-1, keepdims=True)

    # Component of the satellite vector along the anti-sun direction.
    proj = np.sum(sat * -sun_dir, axis=-1)  # >0 => night side
    # Perpendicular distance from the Earth-Sun line.
    perp = np.linalg.norm(sat - (-sun_dir) * proj[..., None], axis=-1)

    sun_dist = np.linalg.norm(sun, axis=-1)
    # Umbra and penumbra cone half-angles.
    alpha_umbra = np.arctan((R_SUN_KM - R_EARTH_KM) / sun_dist)
    alpha_penumbra = np.arctan((R_SUN_KM + R_EARTH_KM) / sun_dist)
    umbra_radius = R_EARTH_KM - proj * np.tan(alpha_umbra)
    penumbra_radius = R_EARTH_KM + proj * np.tan(alpha_penumbra)

    frac = np.where(
        proj <= 0.0,
        0.0,  # day side, never in shadow
        np.clip(
            (penumbra_radius - perp) / np.maximum(penumbra_radius - umbra_radius, 1e-9),
            0.0,
            1.0,
        ),
    )
    return frac if frac.ndim else float(frac)


def sun_elevation_deg(sun_ecef: np.ndarray, site_basis: np.ndarray) -> float:
    """Solar elevation angle (degrees) above a site's local horizon.

    Because the Sun is ~1 AU away, its *direction* alone fixes the elevation;
    the site position is negligible, so we project the Sun direction onto the
    site's ENU up-axis.
    """
    sun_dir = np.asarray(sun_ecef, dtype=float)
    sun_dir = sun_dir / np.linalg.norm(sun_dir)
    up = site_basis[2]
    return float(np.rad2deg(np.arcsin(np.clip(np.dot(sun_dir, up), -1.0, 1.0))))


def target_sunlit(
    sun_ecef: np.ndarray, site_basis: np.ndarray, min_sun_elev_deg: float = 5.0
) -> bool:
    """Whether a ground target is sufficiently illuminated for optical imaging."""
    return sun_elevation_deg(sun_ecef, site_basis) >= min_sun_elev_deg
