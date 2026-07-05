"""Matplotlib visualisations for scenarios, schedules, and benchmarks.

All functions import matplotlib lazily and save to PNG, so the rest of the
package runs in headless environments without the dependency.
"""

from __future__ import annotations

import numpy as np

from ..orbital import geometry


def matplotlib_available() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False


def _new_ax(figsize=(11, 6)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize)
    return plt, fig, ax


def plot_ground_tracks(scenario, eph, result=None, path: str = "ground_tracks.png",
                       max_tracks: int = 30):
    """World map of satellite ground tracks, targets, and (optionally) the plan."""
    plt, fig, ax = _new_ax((12, 6))

    sats = scenario.constellation.satellites[:max_tracks]
    for sat in sats:
        pos = eph.pos_ecef[sat.id]
        lats, lons = [], []
        for p in pos:
            if not np.all(np.isfinite(p)):
                continue
            lat, lon, _ = geometry.ecef_to_geodetic(p)
            lats.append(lat)
            lons.append(lon)
        lons = np.array(lons)
        lats = np.array(lats)
        # Break the line where it wraps across the +/-180 meridian.
        if len(lons) > 1:
            jumps = np.where(np.abs(np.diff(lons)) > 180)[0]
            lons_p = np.insert(lons, jumps + 1, np.nan)
            lats_p = np.insert(lats, jumps + 1, np.nan)
            ax.plot(lons_p, lats_p, lw=0.5, alpha=0.4, color="steelblue")

    # Targets.
    tlons = [r.target.lon_deg for r in scenario.requests]
    tlats = [r.target.lat_deg for r in scenario.requests]
    ax.scatter(tlons, tlats, s=12, c="lightgray", edgecolors="gray",
               linewidths=0.3, label="requests", zorder=3)

    # Served targets and links.
    if result is not None:
        served = {o.target_id for o in result.observations}
        sl = [r.target.lon_deg for r in scenario.requests if r.target.id in served]
        sb = [r.target.lat_deg for r in scenario.requests if r.target.id in served]
        ax.scatter(sl, sb, s=26, c="crimson", edgecolors="darkred",
                   linewidths=0.4, label="scheduled", zorder=4)

    # Ground stations.
    if scenario.constellation.ground_stations:
        gl = [g.lon_deg for g in scenario.constellation.ground_stations]
        gb = [g.lat_deg for g in scenario.constellation.ground_stations]
        ax.scatter(gl, gb, marker="^", s=70, c="seagreen", edgecolors="k",
                   linewidths=0.4, label="ground stations", zorder=5)

    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_yticks(range(-90, 91, 30))
    ax.grid(True, alpha=0.2)
    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    title = f"{scenario.name}: ground tracks & tasking"
    if result is not None:
        title += f"  |  {result.method}: {result.num_requests_served}/{len(scenario.requests)} served"
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_schedule_gantt(scenario, result, path: str = "schedule_gantt.png",
                        max_sats: int = 25):
    """Per-satellite timeline (Gantt) of the scheduled observations."""
    plt, fig, ax = _new_ax((12, 7))
    per_sat = result.per_satellite()
    sat_ids = sorted(per_sat)[:max_sats]
    t0 = scenario.horizon_start

    cmap = plt.get_cmap("viridis")
    for row, sid in enumerate(sat_ids):
        for o in per_sat[sid]:
            x0 = (o.start - t0).total_seconds() / 60.0
            w = max((o.end - o.start).total_seconds() / 60.0, 0.8)
            ax.barh(row, w, left=x0, height=0.7,
                    color=cmap(min(o.value / 5.0, 1.0)), edgecolor="k", linewidth=0.3)

    ax.set_yticks(range(len(sat_ids)))
    ax.set_yticklabels(sat_ids, fontsize=7)
    ax.set_xlabel("Minutes from horizon start")
    ax.set_ylabel("Satellite")
    ax.set_title(
        f"{scenario.name}: schedule ({result.method})  -  "
        f"value={result.total_value:.0f}, {result.num_scheduled} obs, "
        f"{result.num_requests_served} targets"
    )
    ax.grid(True, axis="x", alpha=0.25)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 5))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label="observation value", fraction=0.03, pad=0.01)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_benchmark(df, path: str = "benchmark.png"):
    """Grouped bar chart of captured value by constellation size and method."""
    plt, fig, ax = _new_ax((11, 6))
    sizes = sorted(df["size"].unique())
    methods = ["heuristic", "classical", "hybrid"]
    colors = {"heuristic": "#bdbdbd", "classical": "#6baed6", "hybrid": "#e6550d"}
    width = 0.26
    x = np.arange(len(sizes))
    for k, m in enumerate(methods):
        vals = [float(df[(df["size"] == s) & (df["method"] == m)]["value"].iloc[0]) for s in sizes]
        ax.bar(x + (k - 1) * width, vals, width, label=m, color=colors[m], edgecolor="k", linewidth=0.3)

    # Annotate hybrid efficiency gain.
    for i, s in enumerate(sizes):
        g = float(df[(df["size"] == s) & (df["method"] == "hybrid")]["gain_vs_heuristic_pct"].iloc[0])
        hv = float(df[(df["size"] == s) & (df["method"] == "hybrid")]["value"].iloc[0])
        ax.annotate(f"+{g:.1f}%", (x[i] + width, hv), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=8, color="#a63603")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} sat" for s in sizes])
    ax.set_ylabel("Captured mission value")
    ax.set_title("Hybrid vs classical-exact vs heuristic across constellation sizes")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_method_comparison(scenario, results: dict, path: str = "method_comparison.png"):
    """Bar chart comparing methods on a single scenario (value + targets served)."""
    plt, fig, ax = _new_ax((9, 5.5))
    methods = list(results)
    values = [results[m].total_value for m in methods]
    served = [results[m].num_requests_served for m in methods]
    x = np.arange(len(methods))
    bars = ax.bar(x, values, 0.55, color=["#bdbdbd", "#6baed6", "#e6550d"][: len(methods)],
                  edgecolor="k", linewidth=0.3)
    for b, s in zip(bars, served):
        ax.annotate(f"{s} targets", (b.get_x() + b.get_width() / 2, b.get_height()),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Captured mission value")
    ax.set_title(f"{scenario.name}: method comparison")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
