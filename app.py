"""
AME 310 Interactive Thermodynamics Virtual Lab
SSSF Nozzle + Diffuser: the contraction and diffuser of a low-speed wind tunnel

Run:   streamlit run app.py

Architecture (rubric section 5 - model separate from interface):
    physics/   thermodynamic engine (properties, geometry, losses, solver,
               performance, validation) - no Streamlit imports
    game/      mission management and engineering scoring
    ui/        controls, animation and plots
    app.py     page layout / navigation only
"""
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from physics.geometry import PDR_TUNNEL, GEOMETRY_BLURB, FT
from physics.properties import CP_AIR, R_AIR
from physics.solver import solve, ChokedFlowError, InvalidInputError
from physics.performance import evaluate, DESIGN_FLOW_M3S
from physics import validation as val
from game.scoring import engineering_score
from game.missions import MISSIONS, MISSION_BY_KEY
from ui import controls as ctl
from ui import plots
from ui.animation import tunnel_payload, render

st.set_page_config(page_title="Wind Tunnel Nozzle + Diffuser Lab", page_icon="🌀",
                   layout="wide", initial_sidebar_state="expanded")
ctl.init_state()

st.markdown("""
<style>
 div[data-testid="stMetric"]{background:#161b23;border:1px solid #2a313c;border-radius:10px;padding:8px 12px}
 div[data-testid="stMetricLabel"] p{font-size:0.8rem;color:#9c9c9c}
 .card{background:#161b23;border:1px solid #2a313c;border-radius:12px;padding:16px 18px;height:100%}
 .card h4{margin-top:0}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached physics calls (the cache key is the full parameter tuple)
# ---------------------------------------------------------------------------
@st.cache_data(max_entries=512, show_spinner=False)
def run_case(params_items):
    params = dict(params_items)
    geom, op = ctl.build_case(params)
    try:
        sol = solve(geom, op, n_cells=params["n_cells"])
    except (ChokedFlowError, InvalidInputError) as e:
        return None, None, None, str(e)
    perf = evaluate(sol, fan_rating_W=params["fan_rating_kW"] * 1e3)
    res = val.conservation_residuals(sol)
    return sol, perf, res, None


def run(params):
    return run_case(tuple(sorted(params.items())))


def show_warnings(perf):
    if not perf.warnings:
        st.success("✅ All operating limits satisfied - no warnings.")
    for w in perf.warnings:
        msg = f"**{w.title}.** {w.detail}"
        {"danger": st.error, "caution": st.warning, "info": st.info}[w.level](
            msg, icon={"danger": "⛔", "caution": "⚠️", "info": "ℹ️"}[w.level])


def metric_row(perf, score):
    c = st.columns(4) + st.columns(4)
    c[0].metric("Test-section speed", f"{perf.V_ts:.1f} m/s")
    c[1].metric("Volume flow Q", f"{perf.Q_ts:.1f} m³/s",
                delta=f"{perf.Q_ts - DESIGN_FLOW_M3S:+.1f} vs 41 limit", delta_color="inverse")
    c[2].metric("Dynamic pressure q", f"{perf.q_ts:.0f} Pa")
    c[3].metric("Mach (test section)", f"{perf.M_ts:.3f}")
    c[4].metric("Fan shaft power", f"{perf.fan_power_shaft/1e3:.2f} kW")
    c[5].metric("Energy ratio", f"{perf.energy_ratio:.2f}" if perf.mdot else "-")
    c[6].metric("Diffuser Cp", f"{perf.diffuser_Cp:.3f}",
                delta=f"ideal {perf.diffuser_Cp_ideal:.3f}", delta_color="off")
    c[7].metric("Engineering score", f"{score.total:.0f} / 100", delta=score.grade, delta_color="off")


def score_table(score):
    df = pd.DataFrame([dict(Criterion=n, Points=round(p, 1), Max=m, Basis=note)
                       for n, p, m, note in score.parts])
    st.dataframe(df, hide_index=True, use_container_width=True)


def device_tables(sol, perf):
    """Inlet/outlet conditions and performance of each device."""
    rows = []
    names = ["1 Settling inlet", "2 Nozzle inlet", "3 Nozzle exit = test section",
             "4 Diffuser inlet", "5 Diffuser exit"]
    for k in range(5):
        d = sol.at(k)
        rows.append({"Station": names[k], "A [m²]": d["A"], "V [m/s]": d["V"],
                     "P [kPa]": d["P"] / 1e3, "T [°C]": d["T"] - 273.15, "v [m³/kg]": d["v"],
                     "ρ [kg/m³]": d["rho"], "Mach": d["M"], "P0 [kPa]": d["P0"] / 1e3,
                     "h−h₁ [J/kg]": CP_AIR * (d["T"] - sol.T[0]), "V²/2 [J/kg]": 0.5 * d["V"] ** 2})
    df = pd.DataFrame(rows)
    st.dataframe(df.style.format(precision=4), hide_index=True, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### Nozzle (contraction)")
        st.dataframe(pd.DataFrame({
            "Quantity": ["Static pressure drop P₂−P₃", "Kinetic-energy gain ΔKE", "Enthalpy change Δh",
                         "Δh + ΔKE (adiabatic → 0)", "Temperature change", "Isentropic efficiency η_N",
                         "Velocity ratio V₃/V₂", "Mass flow ṁ"],
            "Value": [f"{perf.nozzle_dP:.1f} Pa", f"{perf.nozzle_dKE:.2f} J/kg",
                      f"{perf.nozzle_dh:.2f} J/kg", f"{perf.nozzle_dh + perf.nozzle_dKE:.3f} J/kg",
                      f"{perf.nozzle_dT:.3f} K", f"{perf.nozzle_eff:.4f}",
                      f"{sol.at(2)['V'] / max(sol.at(1)['V'], 1e-12):.3f}", f"{perf.mdot:.3f} kg/s"]}),
            hide_index=True, use_container_width=True)
    with c2:
        st.markdown("##### Diffuser")
        st.dataframe(pd.DataFrame({
            "Quantity": ["Static pressure rise P₅−P₄", "Kinetic-energy change ΔKE", "Enthalpy change Δh",
                         "Δh + ΔKE (adiabatic → 0)", "Pressure recovery Cp", "Ideal Cp = 1 − 1/AR²",
                         "Diffuser efficiency Cp/Cp,ideal", "Equivalent cone half-angle"],
            "Value": [f"{perf.diffuser_dP:.1f} Pa", f"{perf.diffuser_dKE:.2f} J/kg",
                      f"{perf.diffuser_dh:.2f} J/kg", f"{perf.diffuser_dh + perf.diffuser_dKE:.3f} J/kg",
                      f"{perf.diffuser_Cp:.4f}", f"{perf.diffuser_Cp_ideal:.4f}",
                      f"{perf.diffuser_eff:.4f}", f"{sol.geom.diffuser_equiv_cone_half_angle_deg:.2f}°"]}),
            hide_index=True, use_container_width=True)
    st.caption("With wall heat transfer Q̇ ≠ 0, Δh + ΔKE equals the heat added in that section per kg.")
    st.markdown("##### Overall system")
    st.dataframe(pd.DataFrame({
        "Quantity": ["Total-pressure loss P0,in − P0,exit", "Fan total-pressure rise", "Fan fluid power",
                     "Fan shaft power", "Energy ratio (jet power / fan fluid power)",
                     "Total loss coefficient K (incl. exit dump)", "Entropy generation Ṡgen",
                     "Exergy destroyed T₀Ṡgen", "Wall heat Q̇"],
        "Value": [f"{perf.P0_loss:.2f} Pa", f"{perf.fan_dP:.2f} Pa", f"{perf.fan_power_fluid/1e3:.3f} kW",
                  f"{perf.fan_power_shaft/1e3:.3f} kW", f"{perf.energy_ratio:.3f}", f"{perf.K_total:.4f}",
                  f"{perf.S_gen:.3f} W/K", f"{perf.exergy_destroyed/1e3:.3f} kW",
                  f"{perf.Q_wall/1e3:.2f} kW"]}), hide_index=True, use_container_width=True)


@st.cache_data(max_entries=64, show_spinner=False)
def sweeps(params_items):
    params = dict(params_items)
    vs = np.linspace(5, 60, 12)
    fanP, er = [], []
    for V in vs:
        p = dict(params, speed=float(V), speed_mode="test_section", fan_on=True, n_cells=200)
        sol, perf, _, err = run(p)
        fanP.append(perf.fan_power_shaft / 1e3 if perf else np.nan)
        er.append(perf.energy_ratio if perf else np.nan)
    aos = np.linspace(params["A_ts"] * 1.05, params["A_ts"] * 2.6, 14)
    cp, cpi = [], []
    for Ao in aos:
        p = dict(params, A_out=float(Ao), fan_on=True, n_cells=200,
                 speed=max(params["speed"], 1.0))
        sol, perf, _, err = run(p)
        cp.append(perf.diffuser_Cp if perf else np.nan)
        cpi.append(perf.diffuser_Cp_ideal if perf else np.nan)
    return vs, fanP, er, aos, cp, cpi


def results_view(params, sol, perf, res, score, key="main"):
    metric_row(perf, score)
    st.write("")
    show_warnings(perf)
    components.html(render([tunnel_payload(sol, perf, "PDR wind tunnel")], key=key),
                    height=410)
    tabs = st.tabs(["📈 Axial profiles", "🔧 Nozzle & diffuser states", "⚡ Energy & losses",
                    "🌡️ T–s diagram", "📊 Performance sweeps", "✅ Conservation & score"])
    with tabs[0]:
        st.plotly_chart(plots.axial_profiles([sol], ["PDR wind tunnel"]),
                        use_container_width=True)
        st.caption("Mass conservation: ρAV = const, so V rises ×CR through the nozzle and falls "
                   "×1/AR through the diffuser. Static pressure mirrors V (Bernoulli), while total "
                   "pressure (dashed) only falls - those drops are the irreversibilities the fan pays for.")
    with tabs[1]:
        device_tables(sol, perf)
    with tabs[2]:
        c1, c2 = st.columns(2)
        c1.plotly_chart(plots.energy_exchange(sol), use_container_width=True)
        c2.plotly_chart(plots.loss_breakdown([perf], ["PDR wind tunnel"]),
                        use_container_width=True)
    with tabs[3]:
        st.plotly_chart(plots.ts_diagram([sol], ["PDR wind tunnel"]),
                        use_container_width=True)
        st.caption("Static temperature drops in the nozzle (enthalpy → kinetic energy) and recovers in "
                   "the diffuser. Entropy only increases (2nd law); the horizontal spread is the "
                   "irreversibility from friction, screens and diffuser expansion.")
    with tabs[4]:
        vs, fanP, er, aos, cp, cpi = sweeps(tuple(sorted(params.items())))
        c1, c2 = st.columns(2)
        c1.plotly_chart(plots.sweep_figure(vs, fanP, "Test-section speed [m/s]", "Fan shaft power [kW]",
                                           "Fan power rises ~ V³", marker_x=perf.V_ts),
                        use_container_width=True)
        c2.plotly_chart(plots.sweep_figure(vs, er, "Test-section speed [m/s]", "Energy ratio",
                                           "Energy ratio vs speed (Re effect on friction)",
                                           marker_x=perf.V_ts), use_container_width=True)
        st.plotly_chart(plots.sweep_figure(aos, [cp, cpi], "Diffuser exit area [m²]",
                                           "Pressure-recovery coefficient Cp",
                                           f"Diffuser recovery vs exit area (length {params['L_diff']:.2f} m)",
                                           labels=["Actual Cp", "Ideal Cp = 1 − 1/AR²"],
                                           marker_x=params["A_out"]), use_container_width=True)
        st.caption("Past the stall angle (~5° equivalent cone half-angle) the actual Cp peels away "
                   "from the ideal curve: a bigger exit area stops paying off.")
    with tabs[5]:
        c1, c2, c3 = st.columns(3)
        c1.metric("Mass residual max|ρAV−ṁ|/ṁ", f"{res['mass']:.1e}")
        c2.metric("Energy residual (SFEE)", f"{res['energy']:.1e}")
        c3.metric("Overall energy balance", f"{res['overall_energy']:.1e}")
        st.caption(f"Solved on {sol.n_cells} cells · {sol.newton_iters} Newton iterations · "
                   f"{sol.outer_iters} outer mass-flow iterations · tolerance {sol.tol:.0e}")
        score_table(score)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home():
    st.title("🌀 Wind Tunnel Nozzle + Diffuser Virtual Lab")
    st.markdown(
        "#### AME 310 Interactive Thermodynamics Project · SSSF combination: **nozzle + diffuser**\n"
        "The contraction section of the low-speed wind tunnel is modeled as a nozzle, trading "
        "enthalpy and pressure for speed so that it can reach a max speed within the test section. "
        "The diffuser at the end of the wind tunnel reverses this process to interface with the fan. "
        "Change the area, speed, different nozzle/diffuser sizes, and see the visualizations within "
        "the model of how different parameters change features of the wind tunnel.")
    components.html(render([tunnel_payload(*_home_case(), "PDR tunnel at 27.5 m/s")],
                           key="home", height=330), height=380)
    cols = st.columns(4)
    cards = [
        ("🧪 Free Play", "Free Play", "Operate the tunnel with no restrictions. Change temperature, "
         "speed, specific volume and areas. Save runs for comparison."),
        ("🎯 Mission Mode", "Mission Mode", "Five engineering missions: hit the design point, "
         "handle a hot day, fix a stalled diffuser, repair an inefficient tunnel, beat ER 2.6."),
        ("⚖️ Comparison", "Comparison", "Run two operating cases side by side (PDR design vs a larger "
         "diffuser exit by default) and compare P, T, v, mass flow, energy transfer, fan work and efficiency."),
        ("✅ Validation", "Validation", "Mass & energy conservation, 2nd law, Bernoulli limit, "
         "isentropic limit, grid convergence and solver-tolerance studies."),
    ]
    for col, (title, page, text) in zip(cols, cards):
        with col:
            st.markdown(f"<div class='card'><h4>{title}</h4><p>{text}</p></div>", unsafe_allow_html=True)
            st.button(f"Open {page}", key="go_" + page, use_container_width=True,
                      on_click=lambda p=page: st.session_state.update(page=p))


@st.cache_data(show_spinner=False)
def _home_case():
    sol, perf, _, _ = run(dict(ctl.DEFAULTS))
    return sol, perf


def page_free_play():
    st.title("🧪 Free Play")
    st.caption("No restrictions. Use the equipment controls in the sidebar.")
    params = ctl.current_params()
    sol, perf, res, err = run(params)
    if err:
        st.error(f"⛔ **Physically invalid operating point:** {err} Reduce the speed or enlarge "
                 "the test-section area.")
        return
    score = engineering_score(sol.geom, perf, res)
    c1, c2 = st.columns([3, 1])
    with c2:
        label = st.text_input("Run label", value=f"Run {len(st.session_state['history']) + 1}")
        if st.button("💾 Save run for comparison", use_container_width=True):
            st.session_state["history"].append(dict(label=label, params=params))
            st.toast(f"Saved '{label}' - open Comparison to use it.")
    with c1:
        st.markdown(f"**PDR wind tunnel** · intake {params['T_C']:.1f} °C, "
                    f"v = {params['v']:.3f} m³/kg, P = {sol.op.P_in/1e3:.2f} kPa · "
                    f"ṁ = {perf.mdot:.2f} kg/s")
    results_view(params, sol, perf, res, score, key="free")
    if st.session_state["history"]:
        with st.expander(f"Run log ({len(st.session_state['history'])} saved)"):
            rows = []
            for h in st.session_state["history"]:
                s2, p2, r2, e2 = run(h["params"])
                if p2:
                    rows.append(dict(Run=h["label"], **{
                        "V_ts [m/s]": p2.V_ts, "Q [m³/s]": p2.Q_ts, "Fan [kW]": p2.fan_power_shaft / 1e3,
                        "ER": p2.energy_ratio, "Cp": p2.diffuser_Cp,
                        "Score": engineering_score(s2.geom, p2, r2).total}))
            st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, use_container_width=True)


def _start_mission(key):
    m = MISSION_BY_KEY[key]
    st.session_state["mission"] = key
    st.session_state["locked"] = set(m.locked)
    ctl.load_params(dict(ctl.DEFAULTS, **m.setup))
    st.session_state["mission_submitted"] = None


def _quit_mission():
    st.session_state["mission"] = None
    st.session_state["locked"] = set()


def page_missions():
    st.title("🎯 Mission Mode")
    key = st.session_state.get("mission")
    if key is None:
        st.markdown("Pick a mission. Each one loads a starting setup, locks some controls, and "
                    "checks engineering objectives computed by the thermodynamic model.")
        log = st.session_state["mission_log"]
        for m in MISSIONS:
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                best = log.get(m.key)
                c1.markdown(f"#### {m.title}" + (f"  ·  ✅ best score {best:.0f}" if best else ""))
                c1.write(m.briefing)
                c2.button("Start mission", key="start_" + m.key, on_click=_start_mission,
                          args=(m.key,), use_container_width=True)
        return

    m = MISSION_BY_KEY[key]
    st.subheader(m.title)
    c1, c2 = st.columns([4, 1])
    c1.markdown(f"**Briefing:** {m.briefing}")
    c1.caption(f"💡 Hint: {m.hint}")
    c2.button("✖ Quit mission", on_click=_quit_mission, use_container_width=True)

    params = ctl.current_params()
    sol, perf, res, err = run(params)
    if err:
        st.error(f"⛔ **Physically invalid operating point:** {err}")
        return
    crit = m.check(sol.geom, perf) if perf.mdot > 0 else []
    score = engineering_score(sol.geom, perf, res)
    st.markdown("##### Objectives (live)")
    if not crit:
        st.info("Start the fan to begin.")
    for c in crit:
        st.markdown(f"{'✅' if c.passed else '⬜'} **{c.label}** - current: `{c.value}`")
    ok = bool(crit) and all(c.passed for c in crit)
    if st.button("🏁 Submit run for evaluation", type="primary"):
        st.session_state["mission_submitted"] = dict(params)
    # feedback applies only to the exact settings that were submitted
    if st.session_state.get("mission_submitted") == params:
        if ok:
            st.balloons()
            best = st.session_state["mission_log"].get(key, 0)
            st.session_state["mission_log"][key] = max(best, score.total)
            st.success(f"🎉 **Mission complete!** Engineering score {score.total:.0f}/100 "
                       f"(grade {score.grade}).\n\n**What you learned:** {m.lesson}")
        else:
            failed = [c.label for c in crit if not c.passed] or ["fan is off"]
            st.error("❌ Not yet. Unmet objectives: " + "; ".join(failed) +
                     ". Adjust the controls and submit again.")
        score_table(score)
    st.divider()
    results_view(params, sol, perf, res, score, key="mission")


CASE_DEFAULTS = {
    1: dict(name="PDR design", speed=27.5, T_C=20.0, v=0.8409, A_out=ctl.DEFAULTS["A_out"]),
    2: dict(name="Larger outlet (5.64 ft dia.)", speed=27.5, T_C=20.0, v=0.8409, A_out=2.323),
}


def _case_controls(col, idx):
    """Controls for one comparison case (same PDR tunnel, different operating point)."""
    p0 = ctl.DEFAULTS
    d = CASE_DEFAULTS[idx]
    k = f"cmp{idx}_"
    st.session_state.setdefault(k + "src", "Custom")
    with col:
        st.markdown(f"#### Case {idx}")
        saved = ["Custom"] + [h["label"] for h in st.session_state["history"]]
        src = st.selectbox("Start from", saved, key=k + "src")
        base = dict(p0)
        if src != "Custom":
            base = dict(next(h["params"] for h in st.session_state["history"] if h["label"] == src))
            return base, src
        name = st.text_input("Case name", d["name"], key=k + "name")
        a, b = st.columns(2)
        speed = a.slider("Test-section speed [m/s]", 1.0, 70.0, d["speed"], 0.1, key=k + "speed")
        T_C = a.slider("Temperature [°C]", -20.0, 60.0, d["T_C"], 0.5, key=k + "T")
        v = a.slider("Specific volume [m³/kg]", 0.60, 1.20, d["v"], 0.001, key=k + "v", format="%.3f")
        L_diff = a.slider("Diffuser length [m]", 0.5, 8.0, p0["L_diff"], 0.01, key=k + "Ld")
        A_in = b.slider("Nozzle inlet area A₁ [m²]", 3.0, 16.0, p0["A_in"], 0.01, key=k + "A1")
        A_ts = b.slider("Test-section area A₂ [m²]", 0.6, 3.0, p0["A_ts"], 0.001, key=k + "A2",
                        format="%.3f")
        A_out = b.slider("Diffuser exit area A₃ [m²]", 0.6, 5.0, d["A_out"], 0.001, key=k + "A3",
                         format="%.3f")
        base.update(speed=speed, T_C=T_C, v=v, A_in=A_in, A_ts=A_ts, A_out=A_out, L_diff=L_diff,
                    speed_mode="test_section", fan_on=True)
        return base, name


def page_comparison():
    st.title("⚖️ Comparison Mode")
    st.caption("Two operating cases of the PDR tunnel solved with the same model. By default "
               "Case 2 enlarges the circular diffuser outlet from 5 ft (1.82 m²) to 5.64 ft diameter "
               "(2.32 m², the area of a 5×5 ft square) at the same "
               "test-section speed. Change any speed, temperature, specific volume, area or "
               "diffuser length to compare other conditions.")
    with st.expander("Case set-up", expanded=True):
        c1, c2 = st.columns(2)
        pa, na = _case_controls(c1, 1)
        pb, nb = _case_controls(c2, 2)
    out = []
    for p in (pa, pb):
        sol, perf, res, err = run(p)
        if err:
            st.error(f"⛔ A case is physically invalid: {err}")
            return
        out.append((p, sol, perf, res, engineering_score(sol.geom, perf, res)))
    labels = [f"Case 1 · {na}", f"Case 2 · {nb}"]
    components.html(render([tunnel_payload(o[1], o[2], lab, plots.CASE_COLORS[i])
                            for i, (o, lab) in enumerate(zip(out, labels))],
                           key="cmp", height=320), height=700)

    def row(name, f, fmt="{:.3f}"):
        a, b = f(out[0]), f(out[1])
        return {"Quantity": name, labels[0]: fmt.format(a), labels[1]: fmt.format(b),
                "Difference (2 − 1)": fmt.format(b - a),
                "% change": f"{(b - a) / a * 100:+.2f} %" if abs(a) > 1e-12 else "-"}

    ts = lambda o: o[1].at(2)
    ex = lambda o: o[1].at(4)
    rows = [
        row("Mass flow ṁ [kg/s]", lambda o: o[2].mdot),
        row("Test-section volume flow [m³/s]", lambda o: o[2].Q_ts),
        row("Test-section speed [m/s]", lambda o: o[2].V_ts, "{:.2f}"),
        row("Test-section static pressure [kPa]", lambda o: ts(o)["P"] / 1e3, "{:.4f}"),
        row("Test-section temperature [°C]", lambda o: ts(o)["T"] - 273.15, "{:.3f}"),
        row("Test-section specific volume [m³/kg]", lambda o: ts(o)["v"], "{:.5f}"),
        row("Exit static pressure [kPa]", lambda o: ex(o)["P"] / 1e3, "{:.4f}"),
        row("Exit temperature [°C]", lambda o: ex(o)["T"] - 273.15, "{:.3f}"),
        row("Nozzle KE gain ṁΔKE [kW]", lambda o: o[2].mdot * o[2].nozzle_dKE / 1e3),
        row("Nozzle enthalpy change ṁΔh [kW]", lambda o: o[2].mdot * o[2].nozzle_dh / 1e3),
        row("Diffuser static pressure rise [Pa]", lambda o: o[2].diffuser_dP, "{:.1f}"),
        row("Diffuser Cp", lambda o: o[2].diffuser_Cp, "{:.4f}"),
        row("Diffuser efficiency Cp/Cp,ideal", lambda o: o[2].diffuser_eff, "{:.4f}"),
        row("Total-pressure loss [Pa]", lambda o: o[2].P0_loss, "{:.2f}"),
        row("Fan shaft work [kW]", lambda o: o[2].fan_power_shaft / 1e3),
        row("Energy ratio", lambda o: o[2].energy_ratio),
        row("Entropy generation [W/K]", lambda o: o[2].S_gen),
        row("Tunnel length [ft]", lambda o: o[1].geom.length / FT, "{:.2f}"),
        row("Engineering score", lambda o: o[4].total, "{:.1f}"),
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    for i, o in enumerate(out):
        n_w = [w.title for w in o[2].warnings if w.level != "info"]
        (st.warning if n_w else st.success)(f"{labels[i]}: " + (", ".join(n_w) if n_w else "no warnings"))
    st.plotly_chart(plots.axial_profiles([o[1] for o in out], labels), use_container_width=True)
    c1, c2 = st.columns(2)
    c1.plotly_chart(plots.loss_breakdown([o[2] for o in out], labels), use_container_width=True)
    c2.plotly_chart(plots.ts_diagram([o[1] for o in out], labels), use_container_width=True)


def page_validation():
    st.title("✅ Validation")
    st.caption("Runs on the current Free Play settings (sidebar). Quantitative evidence for the "
               "report's validation section.")
    params = ctl.current_params()
    geom, op = ctl.build_case(params)
    if not op.fan_on or op.speed == 0:
        st.warning("Start the fan (sidebar) to validate a flowing case.")
        return
    try:
        with st.spinner("Running validation suite..."):
            V = _validation(tuple(sorted(params.items())))
    except (ChokedFlowError, InvalidInputError) as e:
        st.error(str(e))
        return
    r = V["residuals"]

    def badge(ok):
        return "✅ PASS" if ok else "❌ FAIL"
    iso, b = V["isentropic"], V["bernoulli"]
    checks = pd.DataFrame([
        ["Mass conservation", "max |ρAV − ṁ| / ṁ", f"{r['mass']:.2e}", "< 1e-8", badge(r["mass"] < 1e-8)],
        ["Energy conservation (local SFEE)", "max |h+V²/2 − h0,expected| / KE", f"{r['energy']:.2e}",
         "< 1e-8", badge(r["energy"] < 1e-8)],
        ["Energy conservation (overall)", "|ṁΔh0 − Q̇| / scale", f"{r['overall_energy']:.2e}", "< 1e-8",
         badge(r["overall_energy"] < 1e-8)],
        ["Ideal-gas law", "max |P − ρRT| / P", f"{V['eos']:.2e}", "< 1e-12", badge(V["eos"] < 1e-12)],
        ["Second law", "Ṡgen [W/K]", f"{V['second_law_S_gen']:.4f}", "≥ 0",
         badge(V["second_law_S_gen"] >= -1e-9)],
        ["Isentropic limit (losses off)", "P0 variation / P0", f"{iso['P0_variation']:.2e}", "= 0",
         badge(iso["P0_variation"] < 1e-12)],
        ["Isentropic limit (losses off)", "Ṡgen [W/K]", f"{iso['S_gen']:.2e}", "≈ 0",
         badge(abs(iso["S_gen"]) < 1e-6)],
        ["Isentropic diffuser recovery", "Cp vs 1 − 1/AR²", f"{iso['Cp']:.4f} vs {iso['Cp_ideal']:.4f}",
         "≈ (+O(M²))", badge(abs(iso["Cp"] - iso["Cp_ideal"]) < 0.02 + 2 * b["M_ts"] ** 2)],
        ["Bernoulli (low-Mach) limit", "nozzle ΔP compressible vs ½ρ(V₂²−V₁²)",
         f"{b['dp_compressible']:.2f} vs {b['dp_bernoulli']:.2f} Pa ({b['rel_diff']*100:+.3f} %)",
         f"|diff| ≈ M²/4 = {b['expected_order']*100:.3f} %",
         badge(abs(b["rel_diff"]) < 2 * b["expected_order"] + 1e-6)],
    ], columns=["Check", "Metric", "Result", "Criterion", "Status"])
    st.dataframe(checks, hide_index=True, use_container_width=True)

    st.markdown("#### Grid convergence (Heun predictor-corrector, expected 2nd order)")
    rows, orders = V["grid"]
    gdf = pd.DataFrame(rows)
    c1, c2 = st.columns([1, 1])
    c1.dataframe(gdf.style.format({"P0_loss": "{:.6f}", "fan_power": "{:.4f}", "Cp": "{:.7f}",
                                   "V_ts": "{:.6f}", "rel_error_vs_finest": "{:.2e}"}),
                 hide_index=True, use_container_width=True)
    c1.caption("Observed order of accuracy p = log₂(e_coarse/e_fine): " +
               ", ".join(f"{o:.2f}" for o in orders))
    import plotly.graph_objects as go
    fig = go.Figure(go.Scatter(x=gdf["cells"][:-1], y=gdf["rel_error_vs_finest"][:-1],
                               mode="lines+markers", name="rel. error in ΔP0",
                               line=dict(color=plots.CASE_COLORS[0], width=2), marker=dict(size=8)))
    ref = gdf["rel_error_vs_finest"].iloc[0] * (gdf["cells"].iloc[0] / gdf["cells"][:-1]) ** 2
    fig.add_trace(go.Scatter(x=gdf["cells"][:-1], y=ref, mode="lines", name="slope −2 reference",
                             line=dict(color=plots.MUTED, dash="dot")))
    fig.update_xaxes(type="log", title="grid cells")
    fig.update_yaxes(type="log", title="relative error vs finest grid")
    c2.plotly_chart(plots._style(fig, 340), use_container_width=True)

    st.markdown("#### Solver-tolerance sensitivity")
    tdf = pd.DataFrame(V["tolerance"])
    st.dataframe(tdf.style.format({"tol": "{:.0e}", "P0_loss": "{:.8f}", "V_ts": "{:.8f}",
                                   "fan_power": "{:.5f}"}), hide_index=True, use_container_width=True)
    st.caption("Results stop changing once the Newton tolerance is ≤ 1e-8: the solution is "
               "independent of solver settings.")


@st.cache_data(max_entries=16, show_spinner=False)
def _validation(params_items):
    params = dict(params_items)
    geom, op = ctl.build_case(params)
    return val.run_all(geom, op)


def page_theory():
    st.title("📘 Theory, assumptions & data")
    st.markdown("### System")
    st.markdown(
        "Control volume: the air between the settling-section inlet (1) and the diffuser exit (5) of "
        "an open-circuit, low-speed wind tunnel. Two SSSF devices in series: the **contraction "
        "(nozzle)** 2→3 and the **diffuser** 4→5, joined by the constant-area test section 3→4. "
        "The fan downstream of 5 supplies the total-pressure lost inside the CV plus the exit "
        "kinetic energy.")
    st.markdown("### Governing equations")
    st.latex(r"\dot m = \rho_1 A_1 V_1 = \rho(x)\,A(x)\,V(x) \quad\text{(mass)}")
    st.latex(r"\dot Q = \dot m\left[(h_5-h_1) + \tfrac{V_5^2-V_1^2}{2}\right],\qquad \dot W_{cv}=0,\ \Delta PE = 0 \quad\text{(SFEE)}")
    st.latex(r"P v = R T,\qquad h = c_p T,\qquad c_p = \frac{\gamma R}{\gamma-1}")
    st.latex(r"\frac{\dot m\sqrt{R T_0}}{A P_0 \sqrt{\gamma}} = M\left(1+\tfrac{\gamma-1}{2}M^2\right)^{-\frac{\gamma+1}{2(\gamma-1)}}")
    st.latex(r"\frac{dP_0}{dx} = -\frac{f}{D_h}q - \frac{K_{set}q_1}{L_{set}} - K_{ex}\,q_4\frac{dA/dx}{A_5-A_4} - P_0\frac{\gamma M^2}{2}\frac{1}{T_0}\frac{dT_0}{dx}")
    st.latex(r"C_p = \frac{P_5-P_4}{q_4},\quad C_{p,ideal}=1-\frac{1}{AR^2},\quad \eta_N=\frac{V_3^2/2}{c_p\left[T_{0,2}-T_{0,2}(P_3/P_{0,2})^{(\gamma-1)/\gamma}\right]}")
    st.latex(r"\dot W_{fan} = \frac{\dot V_5\,\left(P_{0,1}-P_{0,5}+q_5\right)}{\eta_{fan}},\qquad ER = \frac{\tfrac12\rho_3 A_3 V_3^3}{\dot V_5\,(P_{0,1}-P_{0,5}+q_5)}")
    st.latex(r"\dot S_{gen} = \dot m (s_5 - s_1) - \int \frac{\delta \dot Q}{T} \ \ge 0")
    st.markdown("### Modeling assumptions")
    st.markdown("""
1. **Steady state, steady flow** in every device; properties uniform over each cross-section (quasi-1-D).
2. **Ideal gas** air, **constant specific heats** (R = 287.05 J/kg·K, γ = 1.4, cp = γR/(γ−1) = 1004.7 J/kg·K).
3. **No shaft work** inside the CV (the fan is outside, at the exit). **Potential-energy change neglected** (horizontal tunnel).
4. **Adiabatic** walls by default; optional wall heat Q̇ spread uniformly along the tunnel.
5. Kinetic energy is **not** neglected - it is the whole point of a nozzle and diffuser.
6. Flow is **compressible** in the solver (valid to M < 1); incompressible Bernoulli is used only as a validation limit.
7. Irreversibilities are lumped as total-pressure losses: smooth-wall friction (Darcy, Prandtl law, D_h = side), honeycomb + 2 screens (K = 2.0 based on settling q), and a diffuser expansion loss k_e(θ) from Eckert, Mort & Jope (NASA TN D-8243) using the equivalent-cone half-angle.
8. Separation in the diffuser is represented only through k_e(θ) (> 5° = separated); the smooth 5th-order contraction is assumed to stay attached.
9. Open-circuit tunnel: intake total pressure = inlet state; jet leaves the fan at intake static pressure.
10. Fan rating (25 kW) and contraction length (12 ft) are not in the PDR and are assumed.
11. The diffuser's square-to-circle transition is modeled with a wall height growing linearly from 4 ft to 5 ft while the section blends from square to circle: A = h²[1 − (1 − π/4)ξ].
""")
    st.markdown("### Numerical methods")
    st.markdown("""
* **Local state:** Newton–Raphson on the mass-flow function, safeguarded by bisection on 0 < M < 1 (always converges; reports choking when no subsonic root exists).
* **Marching:** Heun's 2nd-order predictor–corrector for P0(x), T0(x) on a uniform grid that includes all section boundaries.
* **Speed set-point:** Illinois (safeguarded regula-falsi) root search for the mass flow giving the requested test-section speed.
* Grid and tolerance studies on the Validation page demonstrate 2nd-order convergence and solver-setting independence.
""")
    st.markdown("### Data from the Wind Tunnel PDR")
    st.dataframe(pd.DataFrame([
        ["Settling section", "12 × 12 ft, 2.4 ft long, honeycomb + 2 × 6-mesh SS304 screens"],
        ["Contraction", "12 × 12 ft → 4 × 4 ft (CR = 9); length assumed 12 ft"],
        ["Test section", "4 × 4 ft, 17 ft long; 41 m³/s design flow"],
        ["Diffuser", "4 × 4 ft square → 5 ft diameter circle over 11.45 ft, 2.5° half-angle"],
        ["Envelope", "≤ 50 ft long, ≤ 13 × 13 ft"],
    ], columns=["Section", "Value used"]), hide_index=True, use_container_width=True)
    st.markdown("### Tunnel geometry")
    g = PDR_TUNNEL
    st.markdown(f"{GEOMETRY_BLURB} Contraction ratio {g.contraction_ratio:.0f}, diffuser area "
                f"ratio {g.diffuser_area_ratio:.3f}, diffuser equivalent-cone half-angle "
                f"{g.diffuser_equiv_cone_half_angle_deg:.2f}°, total length {g.length/FT:.1f} ft. "
                "Areas and the contraction and diffuser lengths can be changed from the controls.")


# ---------------------------------------------------------------------------
# Navigation (main menu)
# ---------------------------------------------------------------------------
PAGES = {"Home": ("🏠", page_home), "Free Play": ("🧪", page_free_play),
         "Mission Mode": ("🎯", page_missions), "Comparison": ("⚖️", page_comparison),
         "Validation": ("✅", page_validation), "Theory": ("📘", page_theory)}

st.sidebar.markdown("## 🌀 Main menu")
st.sidebar.radio("Go to", list(PAGES), key="page", label_visibility="collapsed",
                 format_func=lambda p: f"{PAGES[p][0]}  {p}")
page = st.session_state["page"]
if page != "Mission Mode" and st.session_state.get("mission"):
    _quit_mission()
if page in ("Free Play", "Mission Mode", "Validation"):
    st.sidebar.divider()
    ctl.control_panel()
PAGES[page][1]()
