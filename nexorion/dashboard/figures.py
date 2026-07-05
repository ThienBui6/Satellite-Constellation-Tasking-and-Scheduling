"""Plotly figures for the dashboard: the 2-D world map and the schedule timeline."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .compute import ScenarioData

# Colour palette (dark theme).
_BG = "#0b1021"
_PANEL = "#121931"
_GRID = "#2a3a5e"
_TRACK = "#3d6fb4"
_SAT = "#ffd54a"
_GS = "#36d39a"
_PRIO = ["#6b7aa3", "#5b8def", "#41c7c7", "#f2a541", "#e5484d"]  # priority 1..5


def _priority_color(p: int) -> str:
    return _PRIO[int(np.clip(p, 1, 5)) - 1]


def _break_antimeridian(lat: np.ndarray, lon: np.ndarray):
    """Insert NaNs where a track crosses +/-180 so the map line doesn't wrap."""
    out_lat, out_lon = [], []
    for i in range(len(lon)):
        if i > 0 and abs(lon[i] - lon[i - 1]) > 180:
            out_lat.append(np.nan)
            out_lon.append(np.nan)
        out_lat.append(lat[i])
        out_lon.append(lon[i])
    return out_lat, out_lon


def empty_map(message: str = "Adjust the scenario and the map will update") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color="#9fb0d0", size=14))
    fig.update_geos(visible=False)
    fig.update_layout(paper_bgcolor=_BG, plot_bgcolor=_BG, margin=dict(l=0, r=0, t=0, b=0),
                      height=560)
    return fig


def map_figure(data: ScenarioData, time_index: int, schedule=None,
               projection: str = "natural earth", show_tracks: bool = True,
               max_sats: int = 40) -> go.Figure:
    """World map: ground tracks, live satellite subpoints, targets, GS, active access."""
    ti = int(np.clip(time_index, 0, data.n_times - 1))
    fig = go.Figure()
    sat_ids = data.sat_ids[:max_sats]

    # --- ground tracks (static, faint) ---
    if show_tracks:
        for sid in sat_ids:
            la, lo = _break_antimeridian(data.ground_lat[sid], data.ground_lon[sid])
            fig.add_trace(go.Scattergeo(
                lat=la, lon=lo, mode="lines", line=dict(width=0.7, color=_TRACK),
                opacity=0.35, hoverinfo="skip", showlegend=False))

    # --- ground stations ---
    if data.ground_stations:
        fig.add_trace(go.Scattergeo(
            lat=[g["lat"] for g in data.ground_stations],
            lon=[g["lon"] for g in data.ground_stations],
            text=[g["name"] or g["id"] for g in data.ground_stations],
            mode="markers", marker=dict(symbol="triangle-up", size=10, color=_GS,
                                        line=dict(width=0.5, color="#0b1021")),
            name="ground stations", hovertemplate="%{text}<extra>GS</extra>"))

    # --- targets (coloured by priority; ring if scheduled) ---
    served = set()
    if schedule is not None:
        served = {o["target_id"] for o in schedule.observations}
    fig.add_trace(go.Scattergeo(
        lat=[t["lat"] for t in data.targets],
        lon=[t["lon"] for t in data.targets],
        text=[f"{t['id']} · prio {t['priority']} · {t['sensor']}" for t in data.targets],
        mode="markers",
        marker=dict(
            size=[9 if t["id"] in served else 6 for t in data.targets],
            color=[_priority_color(t["priority"]) for t in data.targets],
            line=dict(width=[1.6 if t["id"] in served else 0.3 for t in data.targets],
                      color=["#ffffff" if t["id"] in served else "#0b1021" for t in data.targets]),
        ),
        name="targets", hovertemplate="%{text}<extra></extra>"))

    # --- active access lines at current time ---
    active = schedule.observations if schedule is not None else data.opportunities
    tgt_pos = {t["id"]: (t["lat"], t["lon"]) for t in data.targets}
    acc_lat, acc_lon = [], []
    busy_sats = set()
    for o in active:
        if o["start_i"] <= ti <= o["end_i"] and o["sat_id"] in data.ground_lat:
            slat = data.ground_lat[o["sat_id"]][ti]
            slon = data.ground_lon[o["sat_id"]][ti]
            tlat, tlon = tgt_pos.get(o["target_id"], (None, None))
            if tlat is None or not np.isfinite(slat):
                continue
            acc_lat += [slat, tlat, np.nan]
            acc_lon += [slon, tlon, np.nan]
            busy_sats.add(o["sat_id"])
    if acc_lat:
        fig.add_trace(go.Scattergeo(
            lat=acc_lat, lon=acc_lon, mode="lines",
            line=dict(width=1.4, color=_SAT), opacity=0.9,
            name="imaging now", hoverinfo="skip"))

    # --- satellite subpoints at current time ---
    s_lat = [data.ground_lat[s][ti] for s in sat_ids]
    s_lon = [data.ground_lon[s][ti] for s in sat_ids]
    s_col = ["#ff5d5d" if s in busy_sats else _SAT for s in sat_ids]
    fig.add_trace(go.Scattergeo(
        lat=s_lat, lon=s_lon,
        text=[f"{s} · {data.sat_alt_km[s][ti]:.0f} km" for s in sat_ids],
        mode="markers",
        marker=dict(symbol="circle", size=8, color=s_col,
                    line=dict(width=0.8, color="#0b1021")),
        name="satellites", hovertemplate="%{text}<extra></extra>"))

    fig.update_geos(
        projection_type=projection, showland=True, landcolor="#16203c",
        showocean=True, oceancolor="#0d1530", showcountries=True,
        countrycolor=_GRID, coastlinecolor=_GRID, coastlinewidth=0.5,
        showframe=False, bgcolor=_BG,
        lataxis=dict(showgrid=True, gridcolor=_GRID, gridwidth=0.4),
        lonaxis=dict(showgrid=True, gridcolor=_GRID, gridwidth=0.4),
    )
    label = data.time_labels[ti] if data.time_labels else ""
    fig.update_layout(
        paper_bgcolor=_BG, plot_bgcolor=_BG, margin=dict(l=0, r=0, t=28, b=0),
        height=560, legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0,
                                font=dict(color="#cdd8f0", size=10), bgcolor="rgba(0,0,0,0)"),
        title=dict(text=f"t = {label}   ·   {len(sat_ids)} satellites",
                   x=0.5, font=dict(color="#cdd8f0", size=13)),
    )
    return fig


def timeline_figure(data: ScenarioData, schedule=None, time_index: int = 0,
                    max_sats: int = 24) -> go.Figure:
    """Per-satellite timeline of access opportunities (faint) and the plan (solid)."""
    step_min = (data.times[1] - data.times[0]).total_seconds() / 60.0 if data.n_times > 1 else 1
    sat_ids = data.sat_ids[:max_sats]
    row = {s: i for i, s in enumerate(sat_ids)}
    fig = go.Figure()

    def segments(records):
        """Batch many horizontal bars into one None-separated line trace."""
        xs, ys = [], []
        for o in records:
            if o["sat_id"] not in row:
                continue
            y = row[o["sat_id"]]
            x0 = o["start_i"] * step_min
            x1 = max(o["end_i"] * step_min, x0 + step_min * 0.6)
            xs += [x0, x1, None]
            ys += [y, y, None]
        return xs, ys

    # Access opportunities (faint, single trace).
    ox, oy = segments(data.opportunities)
    if ox:
        fig.add_trace(go.Scatter(x=ox, y=oy, mode="lines",
                                 line=dict(width=6, color="#26345c"),
                                 hoverinfo="skip", showlegend=False))

    # Scheduled observations (solid line + hover markers at midpoints).
    if schedule is not None and schedule.observations:
        sx, sy = segments(schedule.observations)
        fig.add_trace(go.Scatter(x=sx, y=sy, mode="lines",
                                 line=dict(width=9, color=_SAT),
                                 hoverinfo="skip", showlegend=False))
        mids = [o for o in schedule.observations if o["sat_id"] in row]
        fig.add_trace(go.Scatter(
            x=[(o["start_i"] + o["end_i"]) / 2 * step_min for o in mids],
            y=[row[o["sat_id"]] for o in mids],
            mode="markers", marker=dict(size=1, color=_SAT, opacity=0),
            hovertemplate=["%s → %s<br>value %s<extra></extra>" % (
                o["sat_id"], o["target_id"], o["value"]) for o in mids],
            showlegend=False))

    # Current-time marker.
    tx = int(np.clip(time_index, 0, data.n_times - 1)) * step_min
    fig.add_vline(x=tx, line=dict(color=_SAT, width=1.5, dash="dot"))

    fig.update_layout(
        paper_bgcolor=_PANEL, plot_bgcolor=_PANEL, height=300,
        margin=dict(l=70, r=12, t=10, b=30),
        xaxis=dict(title="minutes from horizon start", color="#9fb0d0",
                   gridcolor=_GRID, zeroline=False),
        yaxis=dict(tickmode="array", tickvals=list(range(len(sat_ids))),
                   ticktext=sat_ids, color="#9fb0d0", gridcolor=_GRID,
                   autorange="reversed"),
    )
    return fig
