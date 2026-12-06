"""Streamlit control panel and session-state helpers (UI only)."""
import streamlit as st

from physics.geometry import SHAPES, SHAPE_BLURBS, FT, A_SETTLING_PDR, A_TEST_PDR, A_EXIT_PDR
from physics.properties import R_AIR
from physics.solver import OperatingPoint
from physics.performance import DEFAULT_FAN_RATING_W

DEFAULTS = dict(
    shape="A", fan_on=True, speed_mode="test_section", speed=27.5, T_C=20.0, v=0.8409,
    A_in=round(A_SETTLING_PDR, 3), A_ts=round(A_TEST_PDR, 3), A_out=round(A_EXIT_PDR, 3),
    L_contr=round(SHAPES["A"].L_contr, 3), L_diff=round(SHAPES["A"].L_diff, 3),
    Q_kW=0.0, fan_eff=0.75, fan_rating_kW=DEFAULT_FAN_RATING_W / 1e3,
    include_losses=True, n_cells=400,
)


def init_state():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault("c_" + k, v)
    st.session_state.setdefault("locked", set())
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("mission", None)
    st.session_state.setdefault("mission_log", {})


def current_params():
    return {k: st.session_state["c_" + k] for k in DEFAULTS}


def load_params(params):
    """Write a parameter dict into the widget state (call from callbacks only)."""
    for k, v in params.items():
        if k in DEFAULTS:
            st.session_state["c_" + k] = v
    sh = params.get("shape")
    if sh and "L_contr" not in params:
        st.session_state["c_L_contr"] = round(SHAPES[sh].L_contr, 3)
        st.session_state["c_L_diff"] = round(SHAPES[sh].L_diff, 3)


def _on_shape_change():
    sh = st.session_state["c_shape"]
    if "L_contr" not in st.session_state["locked"]:
        st.session_state["c_L_contr"] = round(SHAPES[sh].L_contr, 3)
        st.session_state["c_L_diff"] = round(SHAPES[sh].L_diff, 3)


def _reset():
    keep_locked = st.session_state["locked"]
    m = st.session_state.get("mission")
    if m is not None:
        from game.missions import MISSION_BY_KEY
        setup = MISSION_BY_KEY[m].setup
        sh = SHAPES[setup["shape"]]
        load_params(dict(DEFAULTS, L_contr=round(sh.L_contr, 3), L_diff=round(sh.L_diff, 3), **setup))
    else:
        load_params(DEFAULTS)
    st.session_state["locked"] = keep_locked


def build_case(params):
    """Convert UI parameters (C, kW, ...) into physics objects."""
    base = SHAPES[params["shape"]]
    geom = base.with_changes(A_in=params["A_in"], A_ts=params["A_ts"], A_out=params["A_out"],
                             L_contr=params["L_contr"], L_diff=params["L_diff"])
    op = OperatingPoint(T_in=params["T_C"] + 273.15, v_in=params["v"], speed=params["speed"],
                        speed_mode=params["speed_mode"], Q_wall=params["Q_kW"] * 1e3,
                        fan_eff=params["fan_eff"], fan_on=params["fan_on"],
                        include_losses=params["include_losses"])
    return geom, op


def control_panel(show_save=True):
    """Equipment control panel in the sidebar."""
    L = st.session_state["locked"]
    sb = st.sidebar
    sb.markdown("### 🎛️ Equipment controls")

    c1, c2 = sb.columns(2)
    c1.toggle("Fan running", key="c_fan_on", help="Start / stop the tunnel fan.")
    c2.button("↺ Reset", on_click=_reset, use_container_width=True,
              help="Reset all controls to the starting values.")

    sb.radio("Nozzle + diffuser shape", ["A", "B"], key="c_shape", horizontal=True,
             format_func=lambda k: SHAPES[k].name.split(" - ")[0] + " · " +
             SHAPES[k].name.split(" - ")[1].split(" (")[0],
             on_change=_on_shape_change, disabled="shape" in L)
    sb.caption(SHAPE_BLURBS[st.session_state["c_shape"]])

    sb.markdown("**Flow speed**")
    sb.radio("Speed set-point", ["test_section", "inlet"], key="c_speed_mode", horizontal=True,
             format_func=lambda m: "Test section" if m == "test_section" else "Settling inlet",
             disabled="speed_mode" in L, label_visibility="collapsed")
    hi = 70.0 if st.session_state["c_speed_mode"] == "test_section" else 10.0
    if st.session_state["c_speed"] > hi:
        st.session_state["c_speed"] = hi
    sb.slider("Speed [m/s]", 0.0, hi, key="c_speed", step=0.05 if hi > 10 else 0.01,
              disabled="speed" in L,
              help="Fan set-point. In 'Test section' mode the solver finds the mass flow "
                   "that gives this speed in the test section.")

    sb.markdown("**Intake air state**")
    sb.slider("Temperature [°C]", -20.0, 60.0, key="c_T_C", step=0.5, disabled="T_C" in L)
    sb.slider("Specific volume v [m³/kg]", 0.60, 1.20, key="c_v", step=0.001, format="%.3f",
              disabled="v" in L)
    P = R_AIR * (st.session_state["c_T_C"] + 273.15) / st.session_state["c_v"]
    sb.caption(f"Ideal gas → intake pressure P = RT/v = **{P/1e3:.2f} kPa** "
               f"(ρ = {1/st.session_state['c_v']:.3f} kg/m³)")

    sb.markdown("**Areas**")
    sb.slider("Settling / nozzle inlet area A₁ [m²]", 3.0, 16.0, key="c_A_in", step=0.01,
              disabled="A_in" in L)
    sb.slider("Test-section (nozzle exit) area A₂ [m²]", 0.6, 3.0, key="c_A_ts", step=0.001,
              format="%.3f", disabled="A_ts" in L)
    sb.slider("Diffuser exit area A₃ [m²]", 0.6, 5.0, key="c_A_out", step=0.001, format="%.3f",
              disabled="A_out" in L)
    a1, a2, a3 = (st.session_state[k] for k in ("c_A_in", "c_A_ts", "c_A_out"))
    sb.caption(f"Squares: {a1**.5/FT:.2f} ft → {a2**.5/FT:.2f} ft → {a3**.5/FT:.2f} ft · "
               f"CR = {a1/a2:.2f} · diffuser AR = {a3/a2:.3f}")

    with sb.expander("Advanced geometry & operation"):
        st.slider("Contraction length [m]", 0.5, 6.0, key="c_L_contr", step=0.01,
                  disabled="L_contr" in L)
        st.slider("Diffuser length [m]", 0.5, 8.0, key="c_L_diff", step=0.01,
                  disabled="L_diff" in L)
        st.slider("Wall heat transfer to air Q̇ [kW]", -20.0, 20.0, key="c_Q_kW", step=0.5,
                  disabled="Q_kW" in L, help="+ = heating (lights, sun, motor), − = cooling.")
        st.slider("Fan efficiency", 0.40, 0.95, key="c_fan_eff", step=0.01,
                  disabled="fan_eff" in L)
        st.slider("Fan motor rating [kW]", 5.0, 60.0, key="c_fan_rating_kW", step=0.5,
                  disabled="fan_rating_kW" in L,
                  help="Not specified in the PDR; 15 kW assumed.")
        st.checkbox("Include losses (uncheck → ideal isentropic flow)", key="c_include_losses",
                    disabled="include_losses" in L)
        st.select_slider("Solver grid cells", [50, 100, 200, 400, 800, 1600], key="c_n_cells")
    if L:
        sb.caption("🔒 Greyed-out controls are locked by the mission.")
