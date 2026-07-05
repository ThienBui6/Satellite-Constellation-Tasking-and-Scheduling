"""Core scenario data model.

These dataclasses are deliberately free of orbital-mechanics logic: a
:class:`Satellite` carries its TLE lines and physical characteristics, and the
:mod:`nexorion.orbital` layer turns those into propagated state and access
windows.  This keeps the model serialisable and the physics testable in
isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class SensorType(str, Enum):
    """Imaging payload type.

    Optical payloads require the target to be sunlit; SAR (synthetic-aperture
    radar) payloads are illumination-independent and can image through eclipse
    and cloud.  ``ANY`` matches either.
    """

    OPTICAL = "optical"
    SAR = "sar"
    ANY = "any"

    def can_service(self, other: "SensorType") -> bool:
        """Whether a payload of ``self`` type can satisfy a request asking for ``other``."""
        if other is SensorType.ANY or self is SensorType.ANY:
            return True
        return self is other


@dataclass(frozen=True)
class GroundTarget:
    """A point on the Earth to be imaged."""

    id: str
    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0
    name: str = ""


@dataclass
class TaskingRequest:
    """A customer request to image a target within a time window.

    ``value`` is the mission value captured if the request is serviced; by
    convention it is derived from ``priority`` (1=lowest .. 5=highest) unless
    set explicitly.  ``data_volume_gb`` is the on-board storage / downlink cost.
    """

    id: str
    target: GroundTarget
    priority: int = 3
    earliest: Optional[datetime] = None        # None => scenario horizon start
    latest: Optional[datetime] = None          # None => scenario horizon end
    required_sensor: SensorType = SensorType.ANY
    image_duration_s: float = 12.0
    data_volume_gb: float = 1.5
    value: Optional[float] = None              # None => derived from priority

    def effective_value(self) -> float:
        """Mission value of servicing this request."""
        if self.value is not None:
            return float(self.value)
        # Convex weighting so high-priority requests dominate the objective,
        # mirroring operator priority tiers (priority 5 worth ~5x a priority 1).
        return float(self.priority)


@dataclass
class Satellite:
    """A constellation member, identified by its TLE and payload characteristics."""

    id: str
    tle_line1: str
    tle_line2: str
    name: str = ""
    sensor: SensorType = SensorType.OPTICAL
    slew_rate_deg_s: float = 2.0               # agile reorientation rate
    memory_gb: float = 32.0                    # on-board storage budget per plan
    power_budget: float = 100.0               # abstract energy units per plan
    power_per_image: float = 4.0               # energy drawn per observation


@dataclass(frozen=True)
class GroundStation:
    """A downlink ground station."""

    id: str
    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0
    name: str = ""


@dataclass
class Constellation:
    """A set of satellites plus the ground-station network that downlinks them."""

    satellites: list[Satellite] = field(default_factory=list)
    ground_stations: list[GroundStation] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.satellites)

    def satellite(self, sat_id: str) -> Satellite:
        for s in self.satellites:
            if s.id == sat_id:
                return s
        raise KeyError(f"unknown satellite {sat_id!r}")


@dataclass
class Scenario:
    """A complete scheduling scenario: who, what, and over what horizon.

    ``horizon_start`` / ``horizon_end`` bound the planning window; every request
    is serviced (if at all) by an access window inside this interval.
    """

    name: str
    constellation: Constellation
    requests: list[TaskingRequest]
    horizon_start: datetime
    horizon_end: datetime

    def __post_init__(self) -> None:
        if self.horizon_start.tzinfo is None:
            self.horizon_start = self.horizon_start.replace(tzinfo=timezone.utc)
        if self.horizon_end.tzinfo is None:
            self.horizon_end = self.horizon_end.replace(tzinfo=timezone.utc)
        if self.horizon_end <= self.horizon_start:
            raise ValueError("horizon_end must be after horizon_start")

    @property
    def horizon_seconds(self) -> float:
        return (self.horizon_end - self.horizon_start).total_seconds()

    def request(self, req_id: str) -> TaskingRequest:
        for r in self.requests:
            if r.id == req_id:
                return r
        raise KeyError(f"unknown request {req_id!r}")

    def total_value(self) -> float:
        """Sum of all request values - the theoretical ceiling on captured value."""
        return sum(r.effective_value() for r in self.requests)
