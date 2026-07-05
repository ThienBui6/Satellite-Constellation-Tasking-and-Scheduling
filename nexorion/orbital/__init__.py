"""Orbital layer: SGP4 propagation, coordinate geometry, eclipse, access windows."""

from __future__ import annotations

from .propagator import Propagator, EphemerisCache
from .access import AccessWindow, compute_access_windows, build_opportunities, Opportunity
from .eclipse import sun_position_eci, in_eclipse
from . import geometry, tle

__all__ = [
    "Propagator",
    "EphemerisCache",
    "AccessWindow",
    "Opportunity",
    "compute_access_windows",
    "build_opportunities",
    "sun_position_eci",
    "in_eclipse",
    "geometry",
    "tle",
]
