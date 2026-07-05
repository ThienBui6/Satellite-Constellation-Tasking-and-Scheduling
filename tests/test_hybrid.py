"""End-to-end hybrid orchestrator tests (small scenarios for speed)."""

from __future__ import annotations

import time

from nexorion.config import PipelineConfig
from nexorion.scenarios import build_oversubscribed_scenario
from nexorion.hybrid import HybridScheduler
from nexorion.model import TaskingRequest


def _small_scheduler():
    sc = build_oversubscribed_scenario(
        num_satellites=8, num_planes=2, num_requests=30, num_clusters=2,
        horizon_hours=4.0, seed=1,
    )
    cfg = PipelineConfig()
    cfg.hybrid.quantum_timeout_s = 8.0
    cfg.access.max_opportunities_per_request = 4
    sched = HybridScheduler(sc, cfg)
    sched.prepare()
    return sc, sched


def test_hybrid_matches_classical_optimum():
    sc, sched = _small_scheduler()
    clas = sched.solve("classical")
    hyb = sched.solve("hybrid")
    assert clas.optimal and hyb.optimal
    assert abs(hyb.total_value - clas.total_value) < 1e-6
    assert hyb.feasible


def test_hybrid_beats_or_matches_heuristic():
    sc, sched = _small_scheduler()
    heur = sched.solve("heuristic")
    hyb = sched.solve("hybrid")
    assert hyb.total_value >= heur.total_value - 1e-6


def test_graceful_fallback_to_classical_preserves_optimality():
    sc = build_oversubscribed_scenario(
        num_satellites=8, num_planes=2, num_requests=30, num_clusters=2,
        horizon_hours=4.0, seed=1,
    )
    cfg = PipelineConfig()
    cfg.hybrid.use_quantum = False               # quantum unavailable
    cfg.access.max_opportunities_per_request = 4
    sched = HybridScheduler(sc, cfg)
    sched.prepare()
    res = sched.solve("hybrid")
    assert res.optimal and res.feasible
    assert not res.quantum_used


def test_realtime_replan_is_subminute_and_feasible():
    sc, sched = _small_scheduler()
    base = sched.solve("hybrid")
    degraded = [s.id for s in sc.constellation.satellites[:2]]
    t0 = time.time()
    res = sched.replan(base, degraded_sat_ids=degraded, time_limit_s=5.0)
    elapsed = time.time() - t0
    assert elapsed < 60.0                         # sub-minute re-planning
    assert res.feasible
    # No degraded satellite appears in the new plan.
    assert all(o.sat_id not in set(degraded) for o in res.observations)
