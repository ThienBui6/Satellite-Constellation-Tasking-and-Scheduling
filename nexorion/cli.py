"""Command-line interface for the Nexorion hybrid scheduler.

    nexorion demo            end-to-end demo: schedule a scenario three ways
    nexorion schedule        build & schedule a scenario with one method
    nexorion benchmark       hybrid vs classical vs heuristic across sizes
    nexorion replan          demonstrate resilient real-time re-planning

Run ``nexorion <command> -h`` for command-specific options.
"""

from __future__ import annotations

import argparse
import sys

from .config import PipelineConfig
from .model import SensorType, TaskingRequest
from .scenarios import (
    build_oversubscribed_scenario,
    build_demo_scenario,
    build_mixed_sensor_scenario,
)
from .hybrid import HybridScheduler


def _print_result(result, scenario, label=None):
    lab = label or result.method
    print(f"  {lab:>10s}: value={result.total_value:8.1f}  "
          f"obs={result.num_scheduled:4d}  targets={result.num_requests_served:4d}/"
          f"{len(scenario.requests)}  optimal={result.optimal!s:5s}  "
          f"quantum={result.quantum_used!s:5s}  time={result.total_time_s:6.2f}s")


def _mk_config(args) -> PipelineConfig:
    cfg = PipelineConfig()
    cfg.hybrid.use_quantum = not getattr(args, "no_quantum", False)
    cfg.hybrid.quantum_timeout_s = getattr(args, "quantum_timeout", 20.0)
    cfg.access.max_opportunities_per_request = getattr(args, "max_opps", 6)
    return cfg


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_demo(args):
    cfg = _mk_config(args)
    scenario = build_oversubscribed_scenario(
        num_satellites=args.sats, num_planes=max(1, round(args.sats ** 0.5)),
        num_requests=args.requests, num_clusters=max(3, args.sats // 8),
        horizon_hours=args.hours, seed=args.seed,
    )
    print(f"Scenario: {scenario.name}  ({args.sats} satellites, "
          f"{len(scenario.requests)} requests, {args.hours:.1f} h horizon)")
    sched = HybridScheduler(scenario, cfg)
    prob = sched.prepare()
    print(f"Constraint generation: {prob.n} opportunities, {len(prob.conflicts)} "
          f"conflicts, {len(prob.connected_components())} components "
          f"(prep {sched._prepare_time:.1f}s)\n")

    results = {}
    for method in ("heuristic", "classical", "hybrid"):
        results[method] = sched.solve(method)
        _print_result(results[method], scenario)

    base = results["heuristic"].total_value
    opt = results["classical"].total_value
    gain = 100 * (results["hybrid"].total_value - base) / opt if opt else 0.0
    print(f"\n  Hybrid captures {gain:+.1f}% more mission value than the heuristic "
          f"baseline (matches exact optimum: "
          f"{abs(results['hybrid'].total_value - opt) < 1e-6}).")
    ws = results["hybrid"].warm_start
    if ws:
        print(f"  QAOA warm-start: {ws.qaoa_blocks} blocks solved on <= "
              f"{ws.max_qubits_used} qubits, {ws.circuit_evaluations} circuit "
              f"evaluations, {ws.quantum_time_s:.1f}s.")

    if args.plots:
        _save_plots(scenario, sched, results)


def cmd_schedule(args):
    cfg = _mk_config(args)
    scenario = build_oversubscribed_scenario(
        num_satellites=args.sats, num_planes=max(1, round(args.sats ** 0.5)),
        num_requests=args.requests, num_clusters=max(3, args.sats // 8),
        horizon_hours=args.hours, seed=args.seed,
    )
    sched = HybridScheduler(scenario, cfg)
    sched.prepare()
    result = sched.solve(args.method)
    print(f"Scenario: {scenario.name}")
    _print_result(result, scenario)
    if result.notes:
        print(f"  note: {result.notes}")
    print("\n  Per-satellite plan (first 12 satellites):")
    per = result.per_satellite()
    for sid in sorted(per)[:12]:
        obs = per[sid]
        spans = ", ".join(
            f"{o.request_id}@{o.start.strftime('%H:%M:%S')}" for o in obs[:6]
        )
        more = "" if len(obs) <= 6 else f" (+{len(obs) - 6} more)"
        print(f"    {sid}: {len(obs)} obs  [{spans}{more}]")
    if args.plots:
        _save_plots(scenario, sched, {result.method: result})


def cmd_benchmark(args):
    from .benchmark.runner import run_size_sweep, format_table
    sizes = tuple(int(s) for s in args.sizes.split(","))
    print(f"Benchmarking sizes {sizes}  (quantum_timeout={args.quantum_timeout}s)\n")
    result = run_size_sweep(
        sizes=sizes, seed=args.seed, horizon_hours=args.hours,
        quantum_timeout_s=args.quantum_timeout, verbose=True,
    )
    print("\n" + format_table(result))
    if args.out:
        result.to_dataframe().to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")
    if args.plots and _viz_ok():
        from .viz import plot_benchmark
        p = plot_benchmark(result.to_dataframe(), path="benchmark.png")
        print(f"Wrote {p}")


def cmd_ui(args):
    try:
        from .dashboard.app import run as run_ui
    except Exception as exc:  # pragma: no cover - optional UI deps
        print(f"The dashboard needs extra packages: {exc}\n"
              f"Install with:  pip install dash plotly dash-bootstrap-components")
        return
    print(f"Nexorion Mission Workbench -> http://{args.host}:{args.port}  (Ctrl-C to stop)")
    run_ui(host=args.host, port=args.port, debug=args.debug)


def cmd_mixed(args):
    cfg = _mk_config(args)
    scenario = build_mixed_sensor_scenario(
        num_optical=args.optical, num_sar=args.sar, num_requests=args.requests,
        num_clusters=max(3, (args.optical + args.sar) // 6),
        horizon_hours=args.hours, seed=args.seed,
    )
    sched = HybridScheduler(scenario, cfg)
    prob = sched.prepare()

    opt_ids = {s.id for s in scenario.constellation.satellites if s.sensor is SensorType.OPTICAL}
    sar_ids = {s.id for s in scenario.constellation.satellites if s.sensor is SensorType.SAR}
    req_sensor = {r.id: r.required_sensor for r in scenario.requests}
    n_opt_req = sum(1 for r in scenario.requests if r.required_sensor is SensorType.OPTICAL)
    n_sar_req = sum(1 for r in scenario.requests if r.required_sensor is SensorType.SAR)
    sar_night = sum(1 for o in prob.opportunities
                    if o.sat_id in sar_ids and o.sun_elevation_deg < 0)

    print(f"Scenario: {scenario.name}")
    print(f"  {len(opt_ids)} optical + {len(sar_ids)} SAR satellites; "
          f"{len(scenario.requests)} requests "
          f"({n_opt_req} optical-only, {n_sar_req} SAR-only)")
    print(f"  {prob.n} opportunities; {sar_night} are SAR observations in "
          f"darkness (sun below horizon) - infeasible for optical payloads")

    result = sched.solve(args.method)
    served_sar = sum(1 for o in result.observations
                     if req_sensor[o.request_id] is SensorType.SAR)
    served_opt = sum(1 for o in result.observations
                     if req_sensor[o.request_id] is SensorType.OPTICAL)
    by_sar_sat = sum(1 for o in result.observations if o.sat_id in sar_ids)
    _print_result(result, scenario)
    print(f"  SAR-only requests served: {served_sar}/{n_sar_req}; "
          f"optical-only served: {served_opt}/{n_opt_req}")
    print(f"  observations taken by SAR satellites: {by_sar_sat}/{result.num_scheduled}")
    if args.plots:
        _save_plots(scenario, sched, {result.method: result})


def cmd_replan(args):
    cfg = _mk_config(args)
    scenario = build_oversubscribed_scenario(
        num_satellites=args.sats, num_planes=max(1, round(args.sats ** 0.5)),
        num_requests=args.requests, num_clusters=max(3, args.sats // 8),
        horizon_hours=args.hours, seed=args.seed,
    )
    sched = HybridScheduler(scenario, cfg)
    sched.prepare()
    base = sched.solve("hybrid")
    print("Nominal plan:")
    _print_result(base, scenario)

    # Disrupt: jam the first `jam` satellites, inject urgent requests on
    # already-serviceable targets so the re-plan can actually act on them.
    degraded = [s.id for s in scenario.constellation.satellites[: args.jam]]
    served_targets = {o.target_id for o in base.observations}
    pool = [r for r in scenario.requests if r.target.id in served_targets][: args.urgent]
    urgent = [
        TaskingRequest(id=f"URGENT-{k}", target=r.target, priority=5,
                       required_sensor=r.required_sensor,
                       earliest=scenario.horizon_start, latest=scenario.horizon_end)
        for k, r in enumerate(pool)
    ]
    print(f"\nDisruption: jamming {len(degraded)} satellites, injecting "
          f"{len(urgent)} urgent (priority-5) requests ...")
    replanned = sched.replan(base, degraded_sat_ids=degraded, new_requests=urgent,
                             time_limit_s=args.limit)
    _print_result(replanned, scenario, label="replan")
    urg = sum(1 for o in replanned.observations if o.request_id.startswith("URGENT"))
    print(f"  re-optimised in {replanned.total_time_s:.2f}s "
          f"({'sub-minute OK' if replanned.total_time_s < 60 else 'OVER BUDGET'}); "
          f"served {urg}/{len(urgent)} urgent requests; {replanned.notes}")


# --------------------------------------------------------------------------- #
# plotting helper
# --------------------------------------------------------------------------- #
def _viz_ok() -> bool:
    from .viz import matplotlib_available
    if not matplotlib_available():
        print("  (matplotlib not installed - skipping plots)")
        return False
    return True


def _save_plots(scenario, sched, results):
    if not _viz_ok():
        return
    from .viz import plot_ground_tracks, plot_schedule_gantt, plot_method_comparison
    best = results.get("hybrid") or next(iter(results.values()))
    p1 = plot_ground_tracks(scenario, sched.eph, best, path="ground_tracks.png")
    p2 = plot_schedule_gantt(scenario, best, path="schedule_gantt.png")
    print(f"  wrote {p1}, {p2}")
    if len(results) > 1:
        p3 = plot_method_comparison(scenario, results, path="method_comparison.png")
        print(f"  wrote {p3}")


# --------------------------------------------------------------------------- #
# argument parsing
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nexorion", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--sats", type=int, default=24, help="number of satellites")
        sp.add_argument("--requests", type=int, default=150, help="number of tasking requests")
        sp.add_argument("--hours", type=float, default=6.0, help="planning horizon (hours)")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--no-quantum", action="store_true", help="disable QAOA (pure classical)")
        sp.add_argument("--quantum-timeout", type=float, default=20.0,
                        help="QAOA wall-clock budget (s) before classical fall-back")
        sp.add_argument("--max-opps", type=int, default=6,
                        help="max opportunities kept per request")
        sp.add_argument("--plots", action="store_true", help="save PNG visualisations")

    d = sub.add_parser("demo", help="schedule a scenario three ways and compare")
    common(d)
    d.set_defaults(func=cmd_demo)

    s = sub.add_parser("schedule", help="schedule a scenario with one method")
    common(s)
    s.add_argument("--method", choices=["hybrid", "classical", "heuristic"], default="hybrid")
    s.set_defaults(func=cmd_schedule)

    b = sub.add_parser("benchmark", help="size sweep: hybrid vs classical vs heuristic")
    b.add_argument("--sizes", default="10,50,100", help="comma-separated constellation sizes")
    b.add_argument("--hours", type=float, default=6.0)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--quantum-timeout", type=float, default=15.0)
    b.add_argument("--out", default=None, help="write results CSV to this path")
    b.add_argument("--plots", action="store_true")
    b.set_defaults(func=cmd_benchmark)

    u = sub.add_parser("ui", help="launch the interactive mission-workbench dashboard")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=8050)
    u.add_argument("--debug", action="store_true")
    u.set_defaults(func=cmd_ui)

    m = sub.add_parser("mixed", help="schedule a heterogeneous optical + SAR constellation")
    m.add_argument("--optical", type=int, default=18, help="number of optical satellites")
    m.add_argument("--sar", type=int, default=12, help="number of SAR satellites")
    m.add_argument("--requests", type=int, default=160)
    m.add_argument("--hours", type=float, default=6.0)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--method", choices=["hybrid", "classical", "heuristic"], default="hybrid")
    m.add_argument("--no-quantum", action="store_true")
    m.add_argument("--quantum-timeout", type=float, default=15.0)
    m.add_argument("--max-opps", type=int, default=6)
    m.add_argument("--plots", action="store_true")
    m.set_defaults(func=cmd_mixed)

    r = sub.add_parser("replan", help="demonstrate resilient real-time re-planning")
    common(r)
    r.add_argument("--jam", type=int, default=3, help="satellites to disable")
    r.add_argument("--urgent", type=int, default=5, help="urgent requests to inject")
    r.add_argument("--limit", type=float, default=20.0,
                   help="re-plan time limit in seconds (sub-minute)")
    r.set_defaults(func=cmd_replan)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
