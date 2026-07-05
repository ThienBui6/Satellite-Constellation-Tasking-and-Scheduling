"""Dash application: the Nexorion mission workbench.

A sidebar scenario editor drives a live 2-D map and schedule timeline.  Editing
any input re-propagates the constellation (cached); the time slider / play
button animate the constellation across the horizon; a button runs the hybrid
scheduler and overlays the plan.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import dash
from dash import Dash, dcc, html, Input, Output, State, ctx, no_update
import dash_bootstrap_components as dbc

from .compute import default_spec, compute_scenario, run_schedule, _spec_key
from .figures import map_figure, timeline_figure, empty_map

# --------------------------------------------------------------------------- #
# Editor controls — declarative spec so layout and spec-reading stay in sync.
# --------------------------------------------------------------------------- #
SPEC_FIELDS = [
    "num_satellites", "num_planes", "altitude_km", "inclination_deg", "sensor",
    "num_requests", "num_clusters", "cluster_spread_deg",
    "power_budget", "memory_gb",
    "epoch_iso", "horizon_hours", "time_step_s", "seed", "max_opps_per_request",
]


def _slider(cid, lo, hi, step, val, marks=None):
    return dcc.Slider(id=cid, min=lo, max=hi, step=step, value=val,
                      marks=marks, tooltip={"placement": "bottom", "always_visible": False},
                      updatemode="mouseup")


def _labeled(label, control):
    return html.Div([html.Label(label, className="ctl-label"), control], className="ctl")


def _editor():
    d = default_spec()
    constellation = [
        _labeled("Satellites", _slider("num_satellites", 4, 80, 1, d["num_satellites"])),
        _labeled("Orbital planes", _slider("num_planes", 1, 12, 1, d["num_planes"])),
        _labeled("Altitude (km)", dcc.Input(id="altitude_km", type="number", value=d["altitude_km"],
                                            min=300, max=2000, step=10, className="num")),
        _labeled("Inclination (deg)", dcc.Input(id="inclination_deg", type="number",
                                               value=d["inclination_deg"], min=0, max=120, step=1, className="num")),
        _labeled("Payload", dcc.Dropdown(id="sensor", value=d["sensor"], clearable=False,
                 options=[{"label": "Optical", "value": "optical"}, {"label": "SAR", "value": "sar"},
                          {"label": "Any", "value": "any"}, {"label": "Mixed optical+SAR", "value": "mixed"}])),
    ]
    demand = [
        _labeled("Tasking requests", _slider("num_requests", 10, 400, 5, d["num_requests"])),
        _labeled("Demand hotspots", _slider("num_clusters", 1, 20, 1, d["num_clusters"])),
        _labeled("Hotspot spread (deg)", _slider("cluster_spread_deg", 0.5, 10, 0.5, d["cluster_spread_deg"])),
    ]
    budgets = [
        _labeled("Power budget (→ images/sat = /4)", _slider("power_budget", 4, 40, 2, d["power_budget"])),
        _labeled("On-board memory (GB)", _slider("memory_gb", 2, 64, 2, d["memory_gb"])),
    ]
    horizon = [
        _labeled("Epoch (UTC)", dcc.Input(id="epoch_iso", type="text", value=d["epoch_iso"], className="num")),
        _labeled("Horizon (hours)", _slider("horizon_hours", 1, 12, 0.5, d["horizon_hours"])),
        _labeled("Time step (s)", dcc.Dropdown(id="time_step_s", value=d["time_step_s"], clearable=False,
                 options=[{"label": "30 s", "value": 30}, {"label": "60 s", "value": 60},
                          {"label": "120 s", "value": 120}])),
        _labeled("Seed", dcc.Input(id="seed", type="number", value=d["seed"], min=0, step=1, className="num")),
        _labeled("Max opportunities / request", _slider("max_opps_per_request", 1, 8, 1, d["max_opps_per_request"])),
    ]

    def section(title, body):
        return dbc.Card([dbc.CardHeader(title, className="sec-head"),
                         dbc.CardBody(body, className="sec-body")], className="sec")

    return html.Div([
        section("Constellation", constellation),
        section("Demand", demand),
        section("Budgets", budgets),
        section("Horizon", horizon),
        section("Scheduler", [
            _labeled("Method", dcc.Dropdown(id="method", value="classical", clearable=False,
                     options=[{"label": "Classical (exact, fast)", "value": "classical"},
                              {"label": "Hybrid (QAOA warm-start)", "value": "hybrid"},
                              {"label": "Heuristic (greedy)", "value": "heuristic"}])),
            dbc.Button("Run scheduler", id="run-btn", color="warning", className="run-btn w-100"),
            dcc.Loading(html.Div(id="sched-status", className="sched-status"), type="dot"),
            html.Div([
                dbc.Button("Save scenario", id="save-btn", color="secondary", outline=True,
                           size="sm", className="me-2"),
                dcc.Upload(dbc.Button("Load", color="secondary", outline=True, size="sm"),
                           id="load-upload"),
            ], className="io-row"),
            dcc.Download(id="save-download"),
        ]),
    ], className="editor")


def _topbar():
    return html.Div([
        html.Div([
            html.Span("NEXORION", className="brand"),
            html.Span("Mission Workbench", className="brand-sub"),
        ]),
        html.Div(id="metrics", className="metrics"),
    ], className="topbar")


def _viewer():
    return html.Div([
        html.Div([
            html.Div([
                dbc.Button("▶ Play", id="play-btn", color="warning", size="sm", className="play-btn"),
                html.Span("Projection", className="mini-label"),
                dcc.Dropdown(id="projection", value="natural earth", clearable=False, className="proj",
                             options=[{"label": "Flat (Natural Earth)", "value": "natural earth"},
                                      {"label": "Equirectangular", "value": "equirectangular"},
                                      {"label": "Globe (Orthographic)", "value": "orthographic"}]),
                dbc.Checklist(id="show-tracks", options=[{"label": "Ground tracks", "value": "on"}],
                              value=["on"], switch=True, className="tracks-toggle"),
                html.Span("Speed", className="mini-label"),
                dcc.Dropdown(id="speed", value=600, clearable=False, className="speed",
                             options=[{"label": "0.5×", "value": 1200}, {"label": "1×", "value": 600},
                                      {"label": "2×", "value": 300}, {"label": "4×", "value": 150}]),
            ], className="view-controls"),
            dcc.Slider(id="time-slider", min=0, max=180, step=1, value=0, marks=None,
                       tooltip={"placement": "top", "always_visible": False},
                       updatemode="drag", className="time-slider"),
        ], className="view-top"),
        dcc.Graph(id="map", figure=empty_map(), config={"displayModeBar": False}),
        dcc.Graph(id="timeline", config={"displayModeBar": False}),
    ], className="viewer")


def build_layout():
    return dbc.Container(fluid=True, className="root", children=[
        dcc.Store(id="spec-store"),
        dcc.Store(id="sched-store"),
        dcc.Interval(id="anim", interval=600, disabled=True),
        _topbar(),
        dbc.Row([
            dbc.Col(_editor(), width=3, className="sidebar-col"),
            dbc.Col(_viewer(), width=9, className="viewer-col"),
        ], className="g-0 main-row"),
    ])


# --------------------------------------------------------------------------- #
# App + callbacks
# --------------------------------------------------------------------------- #
def create_app() -> Dash:
    app = Dash(__name__, external_stylesheets=[dbc.themes.CYBORG],
               title="Nexorion Mission Workbench", suppress_callback_exceptions=True)
    app.layout = build_layout()
    _register_callbacks(app)
    return app


def _register_callbacks(app: Dash):
    @app.callback(
        Output("spec-store", "data"),
        [Input(f, "value") for f in SPEC_FIELDS],
    )
    def _collect_spec(*vals):
        spec = default_spec()
        for f, v in zip(SPEC_FIELDS, vals):
            if v is not None:
                spec[f] = v
        return spec

    # Resize the time slider to the horizon; reset schedule overlay on spec change.
    @app.callback(
        Output("time-slider", "max"),
        Output("time-slider", "value"),
        Output("sched-store", "data", allow_duplicate=True),
        Input("spec-store", "data"),
        State("time-slider", "value"),
        prevent_initial_call=True,
    )
    def _resize(spec, cur):
        if not spec:
            return no_update, no_update, no_update
        data = compute_scenario(spec)
        n = data.n_times - 1
        val = min(cur or 0, n)
        return n, val, None

    # Animation: advance the slider each tick.
    @app.callback(
        Output("time-slider", "value", allow_duplicate=True),
        Input("anim", "n_intervals"),
        State("time-slider", "value"),
        State("time-slider", "max"),
        prevent_initial_call=True,
    )
    def _tick(_n, val, mx):
        return ((val or 0) + 1) % ((mx or 0) + 1)

    # Play / pause.
    @app.callback(
        Output("anim", "disabled"),
        Output("anim", "interval"),
        Output("play-btn", "children"),
        Output("play-btn", "color"),
        Input("play-btn", "n_clicks"),
        Input("speed", "value"),
        State("anim", "disabled"),
        prevent_initial_call=True,
    )
    def _play(_clicks, speed, disabled):
        # Speed change alone shouldn't toggle play state.
        if ctx.triggered_id == "speed":
            return no_update, int(speed), no_update, no_update
        now_disabled = not disabled
        label = "▶ Play" if now_disabled else "⏸ Pause"
        color = "warning" if now_disabled else "danger"
        return now_disabled, int(speed), label, color

    # Run the scheduler (on demand).
    @app.callback(
        Output("sched-store", "data"),
        Output("sched-status", "children"),
        Input("run-btn", "n_clicks"),
        State("spec-store", "data"),
        State("method", "value"),
        prevent_initial_call=True,
    )
    def _run(_clicks, spec, method):
        if not spec:
            return no_update, "no scenario"
        summary = run_schedule(spec, method)
        msg = (f"{summary.method}: value {summary.total_value:.0f} · "
               f"{summary.num_served}/{summary.num_requests} targets · "
               f"{'optimal' if summary.optimal else 'incumbent'}")
        if summary.method == "hybrid":
            msg += f" · +{summary.gain_vs_heuristic_pct:.1f}% vs heuristic"
        msg += f" · {summary.solve_time_s:.1f}s"
        return {"spec_key": list(map(list, _spec_key(spec))), "summary": asdict(summary)}, msg

    # Main render: map + timeline + metrics.
    @app.callback(
        Output("map", "figure"),
        Output("timeline", "figure"),
        Output("metrics", "children"),
        Input("spec-store", "data"),
        Input("time-slider", "value"),
        Input("projection", "value"),
        Input("show-tracks", "value"),
        Input("sched-store", "data"),
    )
    def _render(spec, t, projection, show_tracks, sched):
        if not spec:
            return empty_map(), no_update, no_update
        data = compute_scenario(spec)
        summary = _matching_summary(sched, spec)
        ti = int(t or 0)
        m = map_figure(data, ti, schedule=summary, projection=projection,
                       show_tracks=bool(show_tracks))
        tl = timeline_figure(data, schedule=summary, time_index=ti)
        return m, tl, _metric_cards(data, summary)

    # Save scenario to JSON.
    @app.callback(
        Output("save-download", "data"),
        Input("save-btn", "n_clicks"),
        State("spec-store", "data"),
        prevent_initial_call=True,
    )
    def _save(_clicks, spec):
        return dict(content=json.dumps(spec, indent=2), filename="nexorion_scenario.json")

    # Load scenario JSON -> push back into every control.
    @app.callback(
        [Output(f, "value", allow_duplicate=True) for f in SPEC_FIELDS],
        Input("load-upload", "contents"),
        prevent_initial_call=True,
    )
    def _load(contents):
        if not contents:
            return [no_update] * len(SPEC_FIELDS)
        import base64
        _, b64 = contents.split(",", 1)
        spec = json.loads(base64.b64decode(b64))
        return [spec.get(f, default_spec()[f]) for f in SPEC_FIELDS]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
class _Sum:
    """Lightweight view over a schedule-summary dict for the figures."""
    def __init__(self, d):
        self.__dict__.update(d)


def _matching_summary(sched, spec):
    if not sched:
        return None
    if [list(p) for p in _spec_key(spec)] != [list(p) for p in sched.get("spec_key", [])]:
        return None  # stale overlay for a different scenario
    return _Sum(sched["summary"])


def _metric_cards(data, summary):
    cards = [
        ("Satellites", len(data.sat_ids)),
        ("Targets", len(data.targets)),
        ("Opportunities", len(data.opportunities)),
        ("Horizon", f"{data.horizon_hours:g} h"),
    ]
    if summary is not None:
        cards += [("Scheduled", summary.num_scheduled),
                  ("Value", f"{summary.total_value:.0f}")]
    return [html.Div([html.Div(str(v), className="m-val"), html.Div(k, className="m-key")],
                     className="metric") for k, v in cards]


def run(host: str = "127.0.0.1", port: int = 8050, debug: bool = False):
    create_app().run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    run(debug=True)
