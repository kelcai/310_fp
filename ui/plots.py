"""Plotly figures. Every figure takes solver output and only draws it.

Colours: categorical slots 1-2 of a CVD-validated palette (blue, orange)
identify CASES; line dash distinguishes static vs. total quantities, so
identity never relies on colour alone.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from physics.properties import CP_AIR, R_AIR

CASE_COLORS = ["#338ced", "#e76624", "#00a888"]
SURFACE = "#11151c"
GRID = "#2a313c"
TEXT = "#d6dbe2"
MUTED = "#9c9c9c"


def _style(fig, height=520):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color=TEXT, size=12), height=height, margin=dict(l=60, r=20, t=50, b=40),
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def _section_shading(fig, geom, rows, cols):
    b = geom.stations
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            for k in (1, 3):   # shade nozzle and diffuser
                fig.add_vrect(x0=b[k], x1=b[k + 1], fillcolor="#ffffff", opacity=0.04,
                              line_width=0, row=r, col=c)


def axial_profiles(sols, labels):
    """6-panel axial distribution: area, velocity, pressure, temperature,
    specific volume and Mach number along the tunnel."""
    fig = make_subplots(rows=3, cols=2, shared_xaxes=True, vertical_spacing=0.09,
                        horizontal_spacing=0.09,
                        subplot_titles=("Area A(x) [m²]", "Velocity V [m/s]",
                                        "Pressure, gauge vs. inlet static [Pa]",
                                        "Temperature [°C]",
                                        "Specific volume v [m³/kg]", "Mach number"))
    for k, (sol, lab) in enumerate(zip(sols, labels)):
        c = CASE_COLORS[k % len(CASE_COLORS)]
        x = sol.x
        Pref = sol.P[0]
        common = dict(legendgroup=lab, line=dict(color=c, width=2))
        fig.add_trace(go.Scatter(x=x, y=sol.A, name=lab, **common), 1, 1)
        fig.add_trace(go.Scatter(x=x, y=sol.V, name=lab, showlegend=False, **common), 1, 2)
        fig.add_trace(go.Scatter(x=x, y=sol.P - Pref, name=f"{lab} static P",
                                 showlegend=False, **common), 2, 1)
        fig.add_trace(go.Scatter(x=x, y=sol.P0 - Pref, name=f"{lab} total P0",
                                 legendgroup=lab, showlegend=False,
                                 line=dict(color=c, width=2, dash="dash")), 2, 1)
        fig.add_trace(go.Scatter(x=x, y=sol.T - 273.15, name=f"{lab} static T",
                                 showlegend=False, **common), 2, 2)
        fig.add_trace(go.Scatter(x=x, y=sol.T0 - 273.15, name=f"{lab} total T0",
                                 legendgroup=lab, showlegend=False,
                                 line=dict(color=c, width=2, dash="dash")), 2, 2)
        fig.add_trace(go.Scatter(x=x, y=1.0 / sol.rho, name=lab, showlegend=False, **common), 3, 1)
        fig.add_trace(go.Scatter(x=x, y=sol.M, name=lab, showlegend=False, **common), 3, 2)
    _section_shading(fig, sols[0].geom, 3, 2)
    fig.update_xaxes(title_text="x along tunnel [m]", row=3, col=1)
    fig.update_xaxes(title_text="x along tunnel [m]", row=3, col=2)
    for ann in fig.layout.annotations:
        ann.font = dict(size=12, color=TEXT)
    fig = _style(fig, 720)
    fig.add_annotation(text="solid = static, dashed = total (stagnation); shaded = nozzle & diffuser",
                       xref="paper", yref="paper", x=1, y=1.08, showarrow=False,
                       font=dict(size=11, color=MUTED), xanchor="right")
    return fig


def energy_exchange(sol):
    """Steady-flow energy equation at each station: enthalpy (rel. inlet) and
    kinetic energy per unit mass. Their sum is the stagnation enthalpy,
    which stays constant (adiabatic) - the visual proof of energy conservation."""
    names = ["Inlet", "Nozzle in", "Test section", "Diffuser in", "Exit"]
    h_rel, ke, h0 = [], [], []
    h_ref = CP_AIR * sol.T[0]
    for k in range(5):
        i = sol.idx(k)
        h_rel.append(CP_AIR * sol.T[i] - h_ref)
        ke.append(0.5 * sol.V[i] ** 2)
        h0.append(h_rel[-1] + ke[-1])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=ke, name="Kinetic energy V²/2", marker_color=CASE_COLORS[0],
                         hovertemplate="%{x}: %{y:.1f} J/kg<extra>KE</extra>"))
    fig.add_trace(go.Bar(x=names, y=h_rel, name="Enthalpy change h − h_inlet",
                         marker_color=CASE_COLORS[1],
                         hovertemplate="%{x}: %{y:.1f} J/kg<extra>Δh</extra>"))
    fig.add_trace(go.Scatter(x=names, y=np.array(h0) - (CP_AIR * sol.T0[0] - h_ref),
                             name="h0 − h0,inlet (should equal q/ṁ)", mode="lines+markers",
                             line=dict(color="#efefef", width=2), marker=dict(size=9)))
    fig.update_layout(barmode="relative", yaxis_title="J/kg",
                      title="Energy exchange: nozzle turns enthalpy into KE, diffuser turns it back")
    return _style(fig, 400)


def loss_breakdown(perfs, labels):
    """Fan load split by mechanism as loss coefficients K (based on test-section q)."""
    names = {"settling": "Honeycomb + screens", "friction_contraction": "Nozzle friction",
             "friction_test": "Test-section friction", "friction_diffuser": "Diffuser friction",
             "diffuser_expansion": "Diffuser expansion/separation", "heating": "Heating (Rayleigh)",
             "exit_dump": "Exit kinetic energy dump"}
    fig = go.Figure()
    for k, (p, lab) in enumerate(zip(perfs, labels)):
        keys = [kk for kk in names if kk in p.loss_K]
        fig.add_trace(go.Bar(y=[names[kk] for kk in keys], x=[p.loss_K[kk] for kk in keys],
                             orientation="h", name=lab, marker_color=CASE_COLORS[k],
                             hovertemplate="%{y}: K = %{x:.4f}<extra>" + lab + "</extra>"))
    fig.update_layout(barmode="group", xaxis_title="Loss coefficient K = ΔP0 / q_test",
                      title="Where the fan power goes", hovermode="closest")
    return _style(fig, 380)


def ts_diagram(sols, labels):
    """T-s diagram of the flow through the tunnel (static states)."""
    fig = go.Figure()
    for k, (sol, lab) in enumerate(zip(sols, labels)):
        s = CP_AIR * np.log(sol.T / sol.T[0]) - R_AIR * np.log(sol.P / sol.P[0])
        c = CASE_COLORS[k]
        fig.add_trace(go.Scatter(x=s, y=sol.T - 273.15, name=lab, mode="lines",
                                 line=dict(color=c, width=2)))
        idx = [sol.idx(j) for j in range(5)]
        fig.add_trace(go.Scatter(x=s[idx], y=sol.T[idx] - 273.15, mode="markers+text",
                                 text=["1", "2", "3", "4", "5"], textposition="top center",
                                 marker=dict(size=9, color=c, line=dict(color=SURFACE, width=2)),
                                 showlegend=False, hoverinfo="skip"))
    fig.update_layout(xaxis_title="s − s_inlet [J/(kg·K)]", yaxis_title="Static temperature [°C]",
                      title="T–s path (1 inlet, 2 nozzle in, 3 test section, 4 diffuser in, 5 exit)",
                      hovermode="closest")
    return _style(fig, 400)


def sweep_figure(xs, ys, x_title, y_title, title, labels=None, marker_x=None):
    """Simple line plot for parameter sweeps (one y-axis only)."""
    fig = go.Figure()
    if not isinstance(ys[0], (list, tuple, np.ndarray)):
        ys = [ys]
    labels = labels or [y_title]
    for k, (y, lab) in enumerate(zip(ys, labels)):
        fig.add_trace(go.Scatter(x=xs, y=y, name=lab, mode="lines+markers",
                                 line=dict(color=CASE_COLORS[k], width=2), marker=dict(size=8)))
    if marker_x is not None:
        fig.add_vline(x=marker_x, line=dict(color=MUTED, dash="dot"),
                      annotation_text="current", annotation_font_color=MUTED)
    fig.update_layout(xaxis_title=x_title, yaxis_title=y_title, title=title)
    return _style(fig, 360)
