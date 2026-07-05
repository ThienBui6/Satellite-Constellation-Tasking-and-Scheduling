"""Mixed optical + SAR constellation tests."""

from __future__ import annotations

from nexorion.config import PipelineConfig
from nexorion.model import SensorType
from nexorion.scenarios import build_mixed_sensor_scenario
from nexorion.hybrid import HybridScheduler


def _prepared():
    sc = build_mixed_sensor_scenario(
        num_optical=10, num_sar=8, num_requests=80, num_clusters=4,
        horizon_hours=6.0, seed=2,
    )
    cfg = PipelineConfig()
    cfg.hybrid.quantum_timeout_s = 6.0
    cfg.access.max_opportunities_per_request = 5
    sched = HybridScheduler(sc, cfg)
    prob = sched.prepare()
    return sc, sched, prob


def test_sar_images_in_darkness_but_optical_does_not():
    sc, sched, prob = _prepared()
    opt_ids = {s.id for s in sc.constellation.satellites if s.sensor is SensorType.OPTICAL}
    sar_ids = {s.id for s in sc.constellation.satellites if s.sensor is SensorType.SAR}
    sar_night = [o for o in prob.opportunities if o.sat_id in sar_ids and o.sun_elevation_deg < 0]
    opt_night = [o for o in prob.opportunities if o.sat_id in opt_ids and o.sun_elevation_deg < 0]
    assert len(sar_night) > 0          # SAR can image at night
    assert len(opt_night) == 0         # optical only images sunlit targets


def test_sensor_routing_is_respected():
    sc, sched, prob = _prepared()
    opt_ids = {s.id for s in sc.constellation.satellites if s.sensor is SensorType.OPTICAL}
    sar_ids = {s.id for s in sc.constellation.satellites if s.sensor is SensorType.SAR}
    req_sensor = {r.id: r.required_sensor for r in sc.requests}
    for o in prob.opportunities:
        rs = req_sensor[o.request_id]
        if rs is SensorType.SAR:
            assert o.sat_id in sar_ids         # SAR-only never routed to optical
        if rs is SensorType.OPTICAL:
            assert o.sat_id in opt_ids         # optical-only never routed to SAR


def test_mixed_schedule_is_optimal_and_feasible():
    sc, sched, prob = _prepared()
    res = sched.solve("hybrid")
    assert res.feasible and res.optimal
    # Every served SAR-only request must have been taken by a SAR satellite.
    sar_ids = {s.id for s in sc.constellation.satellites if s.sensor is SensorType.SAR}
    req_sensor = {r.id: r.required_sensor for r in sc.requests}
    for o in res.observations:
        if req_sensor[o.request_id] is SensorType.SAR:
            assert o.sat_id in sar_ids
