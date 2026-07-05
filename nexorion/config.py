"""Physical constants and configuration objects.

All physical constants are SI unless a ``_KM`` / ``_DEG`` suffix says otherwise.
Configuration dataclasses carry the tunable knobs of the pipeline so that a run
is fully described by a small set of serialisable objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Physical constants
# --------------------------------------------------------------------------- #
MU_EARTH = 398_600.4418            # km^3 / s^2  Earth gravitational parameter
R_EARTH_KM = 6_378.137             # km          WGS-84 equatorial radius
EARTH_FLATTENING = 1.0 / 298.257223563
R_SUN_KM = 695_700.0               # km          solar radius
AU_KM = 149_597_870.7              # km          astronomical unit
OMEGA_EARTH = 7.292_115_146_7e-5   # rad/s       Earth rotation rate
SECONDS_PER_DAY = 86_400.0
J2000_JD = 2_451_545.0             # Julian date of the J2000.0 epoch
DEG = 3.141592653589793 / 180.0    # radians per degree


# --------------------------------------------------------------------------- #
# Configuration dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class AccessConfig:
    """Parameters controlling access-window (visibility) computation."""

    time_step_s: float = 30.0          # propagation step while searching windows
    refine_step_s: float = 2.0         # bisection tolerance for window edges
    min_elevation_deg: float = 20.0    # ground-target elevation mask for imaging
    min_gs_elevation_deg: float = 5.0  # ground-station elevation mask for downlink
    max_off_nadir_deg: float = 45.0    # agile-pointing field of regard half-angle
    max_opportunities_per_request: int = 0  # keep top-K by value (0 = unlimited)


@dataclass
class SchedulingConfig:
    """Parameters controlling the scheduling problem construction."""

    slew_settle_s: float = 8.0         # fixed settling time added to every slew
    default_image_duration_s: float = 12.0
    # Penalty multiplier applied to conflict edges in the QUBO relative to the
    # largest single-request value.  Must be > 1 so violating a constraint never
    # pays off.  1.5 gives a comfortable margin.
    conflict_penalty_factor: float = 1.5


@dataclass
class QAOAConfig:
    """Parameters controlling the QAOA warm-start layer."""

    reps: int = 2                      # QAOA depth p (number of cost+mixer layers)
    max_qubits: int = 16               # largest component QAOA solves whole
    partition_size: int = 12           # block size when splitting large components
    optimizer: str = "COBYLA"          # scipy.optimize.minimize method
    maxiter: int = 100                 # classical outer-loop iteration budget
    restarts: int = 2                  # multi-start count to dodge local minima
    shots: int = 4096                  # sampling shots for bitstring extraction
    seed: int = 7
    warm_start_epsilon: float = 0.1    # regularised rounding bound (Egger et al.)
    backend: str = "statevector"       # statevector | primitive | aer | ibm_runtime
    backend_options: dict = field(default_factory=dict)  # passed to make_backend


@dataclass
class HybridConfig:
    """Top-level orchestration parameters."""

    use_quantum: bool = True           # master switch; False => pure-classical
    quantum_timeout_s: float = 60.0    # fall back to classical if QAOA exceeds this
    milp_time_limit_s: float = 30.0    # CBC wall-clock cap per solve
    milp_gap: float = 0.0              # 0 => prove optimality (subject to time limit)
    realtime_milp_time_limit_s: float = 15.0  # tighter (still sub-minute) cap for re-planning


@dataclass
class PipelineConfig:
    """Bundle of every sub-configuration; the single object a run is built from."""

    access: AccessConfig = field(default_factory=AccessConfig)
    scheduling: SchedulingConfig = field(default_factory=SchedulingConfig)
    qaoa: QAOAConfig = field(default_factory=QAOAConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
