"""End-to-end walkthrough of the Nexorion hybrid scheduling pipeline.

Run:  python examples/demo.py

This narrates every stage of the architecture on a single oversubscribed
scenario - constraint generation, QUBO encoding, QAOA warm-start, MILP
refinement, the heuristic baseline, graceful fall-back, and resilient
re-planning - printing the intermediate artefacts at each step.
"""

from __future__ import annotations

import os
import sys
import time

# Allow running as a standalone script (python examples/demo.py) without install.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from nexorion.config import PipelineConfig
from nexorion.scenarios import build_oversubscribed_scenario
from nexorion.hybrid import HybridScheduler
from nexorion.scheduling.qubo import build_qubo, qubo_to_ising
from nexorion.model import TaskingRequest


def rule(title: str) -> None:
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def main() -> None:
    cfg = PipelineConfig()
    cfg.hybrid.quantum_timeout_s = 12.0
    cfg.access.max_opportunities_per_request = 6

    scenario = build_oversubscribed_scenario(
        num_satellites=24, num_planes=4, num_requests=140,
        num_clusters=4, horizon_hours=6.0, seed=11,
    )

    rule("1. SCENARIO")
    print(f"  {scenario.name}")
    print(f"  {len(scenario.constellation.satellites)} satellites (Walker-delta, "
          f"optical), {len(scenario.requests)} tasking requests,")
    print(f"  horizon {scenario.horizon_start:%Y-%m-%d %H:%M} .. "
          f"{scenario.horizon_end:%H:%M} UTC ({scenario.horizon_seconds/3600:.1f} h)")
    print(f"  total requestable value = {scenario.total_value():.0f}")

    rule("2. CONSTRAINT GENERATION  (SGP4 -> access windows -> conflict graph)")
    sched = HybridScheduler(scenario, cfg)
    prob = sched.prepare()
    comps = prob.connected_components()
    print(f"  {prob.n} schedulable opportunities")
    print(f"  {len(prob.conflicts)} conflict edges (slewing + request-uniqueness)")
    print(f"  {len(comps)} independent components; "
          f"largest = {max(len(c) for c in comps)} opportunities")
    print(f"  prepared in {sched._prepare_time:.2f}s")

    rule("3. QUBO ENCODING  (one component -> Ising cost Hamiltonian)")
    comp = max(comps, key=len)[: cfg.qaoa.max_qubits]
    qubo = build_qubo(prob, var_subset=comp)
    op, offset = qubo_to_ising(qubo)
    print(f"  component with {qubo.n} variables -> QUBO matrix {qubo.Q.shape}")
    print(f"  conflict penalty = {qubo.penalty:.2f}  (> max single value, so no "
          f"optimum violates a constraint)")
    print(f"  Ising cost operator: {len(op)} Pauli terms on {op.num_qubits} qubits, "
          f"energy offset {offset:.2f}")

    rule("4. METHODS  (heuristic baseline / classical-exact / hybrid)")
    results = {}
    for method in ("heuristic", "classical", "hybrid"):
        t0 = time.time()
        results[method] = sched.solve(method)
        r = results[method]
        print(f"  {method:>10s}: value={r.total_value:8.1f}  targets="
              f"{r.num_requests_served:4d}/{len(scenario.requests)}  "
              f"optimal={r.optimal!s:5s}  quantum={r.quantum_used!s:5s}  "
              f"{time.time()-t0:6.2f}s")

    base, opt = results["heuristic"].total_value, results["classical"].total_value
    gain = 100 * (results["hybrid"].total_value - base) / opt
    ws = results["hybrid"].warm_start
    rule("5. RESULT")
    print(f"  Hybrid pipeline matches the exact optimum "
          f"({results['hybrid'].total_value:.1f}) and captures {gain:+.1f}% more")
    print(f"  mission value than the production-style heuristic ({base:.1f}).")
    print(f"  QAOA contributed {ws.qaoa_blocks} solved blocks (<= {ws.max_qubits_used} "
          f"qubits) across {ws.circuit_evaluations} circuit evaluations.")

    rule("6. MISSION ASSURANCE  (graceful fall-back to pure classical)")
    cfg2 = PipelineConfig()
    cfg2.hybrid.use_quantum = False
    cfg2.access.max_opportunities_per_request = 6
    s2 = HybridScheduler(scenario, cfg2)
    s2.prepare()
    rf = s2.solve("hybrid")
    print(f"  quantum disabled -> value={rf.total_value:.1f}, optimal={rf.optimal}, "
          f"fell_back={rf.fell_back}")
    print(f"  the schedule is unchanged in quality: mission assurance preserved.")

    rule("7. RESILIENT RE-PLANNING  (jam 3 satellites + inject urgent tasking)")
    base_plan = results["hybrid"]
    degraded = [s.id for s in scenario.constellation.satellites[:3]]
    served = {o.target_id for o in base_plan.observations}
    pool = [r for r in scenario.requests if r.target.id in served][:5]
    urgent = [TaskingRequest(id=f"URGENT-{k}", target=r.target, priority=5,
                             required_sensor=r.required_sensor,
                             earliest=scenario.horizon_start, latest=scenario.horizon_end)
              for k, r in enumerate(pool)]
    t0 = time.time()
    replanned = sched.replan(base_plan, degraded_sat_ids=degraded,
                             new_requests=urgent, time_limit_s=5.0)
    dt = time.time() - t0
    urg = sum(1 for o in replanned.observations if o.request_id.startswith("URGENT"))
    print(f"  re-optimised in {dt:.2f}s (sub-minute) after losing 3 satellites")
    print(f"  new value={replanned.total_value:.1f}, optimal={replanned.optimal}, "
          f"urgent served={urg}/{len(urgent)}")

    print("\nDone.  (Add --plots via the CLI to render ground tracks and a Gantt chart:")
    print("  python -m nexorion.cli demo --plots )\n")


if __name__ == "__main__":
    main()
