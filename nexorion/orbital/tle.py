"""TLE synthesis and Walker-constellation generation.

The white paper notes Nexorion's substrate "processes over 10,000 Two-Line
Element datasets".  To exercise the scheduler at realistic constellation sizes
we synthesise valid TLEs for a Walker-delta constellation from mean orbital
elements, with correct fixed-column formatting and checksums so they round-trip
through any standard SGP4 parser.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from ..config import MU_EARTH, R_EARTH_KM, SECONDS_PER_DAY
from ..model import Satellite, SensorType

# A real ISS TLE, kept for parser sanity checks and examples.
ISS_TLE = (
    "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9001",
    "2 25544  51.6400 208.9163 0006317  69.9862 290.1958 15.50103472 10001",
)


# --------------------------------------------------------------------------- #
# Low-level TLE field formatting
# --------------------------------------------------------------------------- #
def _checksum(line68: str) -> int:
    """TLE checksum: sum of digits (minus signs = 1) of the first 68 columns mod 10."""
    total = 0
    for ch in line68[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def _format_exp_field(value: float) -> str:
    """Format a value into the 8-char assumed-decimal exponent field (e.g. BSTAR)."""
    if value == 0.0:
        return " 00000+0"
    sign = "-" if value < 0 else " "
    mag = abs(value)
    exp = int(np.floor(np.log10(mag))) + 1
    mantissa = int(round(mag / (10.0 ** exp) * 1e5))
    if mantissa >= 100000:  # rounding spilled a digit
        mantissa //= 10
        exp += 1
    esign = "-" if exp < 0 else "+"
    return f"{sign}{mantissa:05d}{esign}{abs(exp):d}"


def _epoch_fields(epoch: datetime) -> tuple[int, float]:
    """Return (two-digit year, day-of-year with fraction) for the TLE epoch."""
    if epoch.tzinfo is None:
        epoch = epoch.replace(tzinfo=timezone.utc)
    epoch = epoch.astimezone(timezone.utc)
    year_start = datetime(epoch.year, 1, 1, tzinfo=timezone.utc)
    doy = (epoch - year_start).total_seconds() / SECONDS_PER_DAY + 1.0
    return epoch.year % 100, doy


def mean_motion_rev_per_day(altitude_km: float) -> float:
    """Mean motion (rev/day) for a circular orbit at ``altitude_km``."""
    a = R_EARTH_KM + altitude_km
    n_rad_s = np.sqrt(MU_EARTH / a**3)
    return n_rad_s * SECONDS_PER_DAY / (2.0 * np.pi)


def format_tle(
    catalog_number: int,
    epoch: datetime,
    inclination_deg: float,
    raan_deg: float,
    eccentricity: float,
    arg_perigee_deg: float,
    mean_anomaly_deg: float,
    mean_motion_rev_day: float,
    bstar: float = 0.0,
    element_set: int = 999,
    rev_number: int = 1,
    intl_designator: str = "",
) -> tuple[str, str]:
    """Build a correctly formatted, checksummed (line1, line2) TLE pair."""
    yy, doy = _epoch_fields(epoch)
    if not intl_designator:
        intl_designator = f"{yy:02d}001A"
    intl = f"{intl_designator:<8s}"[:8]

    # ---- Line 1 (columns are 1-indexed in the comments) ----
    l1 = (
        "1 "
        f"{catalog_number:05d}"        # 03-07
        "U "                           # 08 class, 09 space
        f"{intl}"                      # 10-17
        " "                            # 18
        f"{yy:02d}{doy:012.8f}"        # 19-32 epoch
        " "                            # 33
        " .00000000"                   # 34-43 ndot/2 (no decay for synthetic sats)
        " "                            # 44
        " 00000+0"                     # 45-52 nddot/6
        " "                            # 53
        f"{_format_exp_field(bstar)}"  # 54-61 bstar
        " 0 "                          # 62 space, 63 ephem type, 64 space
        f"{element_set:4d}"            # 65-68
    )
    l1 += str(_checksum(l1))

    # ---- Line 2 ----
    ecc7 = f"{int(round(eccentricity * 1e7)):07d}"
    l2 = (
        "2 "
        f"{catalog_number:05d}"        # 03-07
        " "                            # 08
        f"{inclination_deg:8.4f}"      # 09-16
        " "                            # 17
        f"{raan_deg:8.4f}"             # 18-25
        " "                            # 26
        f"{ecc7}"                      # 27-33
        " "                            # 34
        f"{arg_perigee_deg:8.4f}"      # 35-42
        " "                            # 43
        f"{mean_anomaly_deg:8.4f}"     # 44-51
        " "                            # 52
        f"{mean_motion_rev_day:11.8f}" # 53-63
        f"{rev_number:5d}"             # 64-68
    )
    l2 += str(_checksum(l2))
    return l1, l2


# --------------------------------------------------------------------------- #
# Walker-delta constellation
# --------------------------------------------------------------------------- #
def walker_delta(
    num_satellites: int,
    num_planes: int,
    inclination_deg: float = 53.0,
    altitude_km: float = 550.0,
    epoch: datetime | None = None,
    phasing_factor: int = 1,
    eccentricity: float = 1e-4,
    sensor: SensorType = SensorType.OPTICAL,
    slew_rate_deg_s: float = 2.0,
    name_prefix: str = "NEX",
    catalog_base: int = 80000,
) -> list[Satellite]:
    """Generate a Walker-delta constellation ``i:num_satellites/num_planes/F``.

    Satellites are spread evenly in mean anomaly within each plane, planes are
    spread evenly in RAAN, and inter-plane phasing follows the Walker phasing
    factor.  Returns ready-to-use :class:`Satellite` objects.
    """
    if epoch is None:
        epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
    if num_satellites % num_planes != 0:
        # Fall back to as-even-as-possible distribution.
        per_plane = int(np.ceil(num_satellites / num_planes))
    else:
        per_plane = num_satellites // num_planes

    mm = mean_motion_rev_per_day(altitude_km)
    sats: list[Satellite] = []
    total = num_satellites
    idx = 0
    for p in range(num_planes):
        raan = (360.0 / num_planes) * p
        for s in range(per_plane):
            if idx >= total:
                break
            mean_anom = (360.0 / per_plane) * s + (360.0 * phasing_factor / total) * p
            mean_anom %= 360.0
            catnum = catalog_base + idx
            l1, l2 = format_tle(
                catalog_number=catnum,
                epoch=epoch,
                inclination_deg=inclination_deg,
                raan_deg=raan % 360.0,
                eccentricity=eccentricity,
                arg_perigee_deg=0.0,
                mean_anomaly_deg=mean_anom,
                mean_motion_rev_day=mm,
                element_set=999,
                rev_number=1,
            )
            sats.append(
                Satellite(
                    id=f"{name_prefix}-{idx:03d}",
                    name=f"{name_prefix}-{idx:03d} (plane {p})",
                    tle_line1=l1,
                    tle_line2=l2,
                    sensor=sensor,
                    slew_rate_deg_s=slew_rate_deg_s,
                )
            )
            idx += 1
    return sats
