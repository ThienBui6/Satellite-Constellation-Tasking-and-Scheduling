"""Run a scenario and export a compact JSON the web dashboard renders.

    python app/export.py        ->  app/data.json

The dashboard (app/index.html) is a single static page; this script produces
the real scheduler output it visualises (ground tracks, targets, the schedule
under each method, and summary stats).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nexorion.config import PipelineConfig
from nexorion.scenarios import build_oversubscribed_scenario
from nexorion.hybrid import HybridScheduler
from nexorion.orbital import geometry


def ground_track(eph, sat_id, stride):
    """Sub-sampled [lon, lat] polyline for one satellite over the horizon."""
    pts = []
    pos = eph.pos_ecef[sat_id]
    for i in range(0, len(pos), stride):
        p = pos[i]
        if not np.all(np.isfinite(p)):
            continue
        lat, lon, _ = geometry.ecef_to_geodetic(p)
        pts.append([round(float(lon), 2), round(float(lat), 2)])
    return pts


def main():
    cfg = PipelineConfig()
    cfg.hybrid.quantum_timeout_s = 8.0
    cfg.access.max_opportunities_per_request = 5

    scenario = build_oversubscribed_scenario(
        num_satellites=16, num_planes=4, num_requests=70, num_clusters=4,
        horizon_hours=3.0, power_budget=12, memory_gb=6, cluster_spread_deg=3.0,
        seed=7,
    )
    sched = HybridScheduler(scenario, cfg)
    prob = sched.prepare()

    results = {m: sched.solve(m) for m in ("heuristic", "hybrid")}
    horizon_min = scenario.horizon_seconds / 60.0
    t0 = scenario.horizon_start

    # Compact satellite id -> short index.
    sats = scenario.constellation.satellites
    sid_idx = {s.id: i for i, s in enumerate(sats)}

    targets = [
        {"id": r.target.id, "lat": round(r.target.lat_deg, 3),
         "lon": round(r.target.lon_deg, 3), "prio": r.priority}
        for r in scenario.requests
    ]

    def pack(result):
        obs = []
        for o in result.observations:
            obs.append({
                "sat": sid_idx[o.sat_id],
                "tgt": o.target_id,
                "s": round((o.start - t0).total_seconds() / 60.0, 2),
                "e": round((o.end - t0).total_seconds() / 60.0, 2),
                "v": round(o.value, 2),
            })
        return {
            "value": round(result.total_value, 1),
            "scheduled": result.num_scheduled,
            "served": result.num_requests_served,
            "optimal": bool(result.optimal),
            "quantum": bool(result.quantum_used),
            "qaoa_blocks": int(result.warm_start.qaoa_blocks) if result.warm_start else 0,
            "served_ids": sorted({o.target_id for o in result.observations}),
            "obs": obs,
        }

    stride = max(1, len(sched.eph) // 90)
    data = {
        "scenario": scenario.name,
        "horizon_min": round(horizon_min, 1),
        "n_sats": len(sats),
        "n_requests": len(scenario.requests),
        "n_opportunities": prob.n,
        "n_conflicts": len(prob.conflicts),
        "tracks": [ground_track(sched.eph, s.id, stride) for s in sats],
        "targets": targets,
        "stations": [
            {"name": g.name, "lat": round(g.lat_deg, 3), "lon": round(g.lon_deg, 3)}
            for g in scenario.constellation.ground_stations
        ],
        "methods": {m: pack(r) for m, r in results.items()},
        "total_value": round(scenario.total_value(), 1),
    }
    h = results["heuristic"].total_value
    o = results["hybrid"].total_value
    data["gain_pct"] = round(100 * (o - h) / o, 1) if o else 0.0

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")
    with open(out, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(f"wrote {out}  ({os.path.getsize(out)//1024} KB)")
    print(f"  {data['n_sats']} sats, {data['n_requests']} requests, "
          f"heuristic={h:.0f} hybrid={o:.0f} gain={data['gain_pct']}%")


if __name__ == "__main__":
    main()
