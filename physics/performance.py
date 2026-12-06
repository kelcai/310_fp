"""Engineering performance metrics and operating-limit warnings.

Everything here is computed from a :class:`physics.solver.FlowSolution`,
so the "game" layer never invents numbers of its own.
"""
from dataclasses import dataclass, field
import math

from .properties import CP_AIR, R_AIR, GAMMA, entropy_change

# Design limits taken from the PDR slides (or stated assumptions)
DESIGN_FLOW_M3S = 41.0          # TSG-002 / DIF-002: structural design flow rate
SEPARATION_ANGLE_DEG = 5.0      # equivalent-cone half-angle where diffusers stall
CAUTION_ANGLE_DEG = 3.5
CR_MIN, CR_MAX = 6.0, 12.0      # usual contraction-ratio design window
MACH_INCOMPRESSIBLE = 0.3
DEFAULT_FAN_RATING_W = 15_000.0  # assumed fan motor rating (not in slides)


@dataclass
class Warning_:
    level: str      # "info", "caution", "danger"
    title: str
    detail: str


@dataclass
class Performance:
    # flow
    V_in: float = 0.0
    V_ts: float = 0.0
    V_out: float = 0.0
    M_ts: float = 0.0
    q_ts: float = 0.0
    Q_ts: float = 0.0              # volumetric flow in test section [m^3/s]
    mdot: float = 0.0
    Re_ts: float = 0.0
    # nozzle (contraction)
    nozzle_dP: float = 0.0         # static pressure drop P1 - P_ts [Pa]
    nozzle_dKE: float = 0.0        # kinetic-energy gain per kg [J/kg]
    nozzle_dh: float = 0.0         # enthalpy change per kg [J/kg]
    nozzle_eff: float = 0.0        # isentropic nozzle efficiency
    nozzle_dT: float = 0.0
    # diffuser
    diffuser_dP: float = 0.0       # static pressure rise [Pa]
    diffuser_Cp: float = 0.0       # actual pressure-recovery coefficient
    diffuser_Cp_ideal: float = 0.0
    diffuser_eff: float = 0.0      # Cp / Cp_ideal
    diffuser_dKE: float = 0.0
    diffuser_dh: float = 0.0
    diffuser_dT: float = 0.0
    # whole tunnel
    P0_loss: float = 0.0           # Pa
    K_total: float = 0.0           # loss coefficient based on q_ts (incl. exit dump)
    fan_dP: float = 0.0            # fan total-pressure rise needed [Pa]
    fan_power_fluid: float = 0.0   # W
    fan_power_shaft: float = 0.0   # W
    energy_ratio: float = 0.0      # jet power / fan fluid power
    S_gen: float = 0.0             # entropy generation rate [W/K]
    exergy_destroyed: float = 0.0  # T_in * S_gen [W]
    Q_wall: float = 0.0
    loss_K: dict = field(default_factory=dict)   # per-mechanism K (based on q_ts)
    warnings: list = field(default_factory=list)


def evaluate(sol, fan_rating_W=DEFAULT_FAN_RATING_W):
    """Compute performance metrics and warnings for a solution."""
    g, op = sol.geom, sol.op
    p = Performance(Q_wall=op.Q_wall)
    warns = []
    p.warnings = warns

    # ---- geometry-only checks (shown even with the fan off) -------------
    th = g.diffuser_equiv_cone_half_angle_deg
    if th > SEPARATION_ANGLE_DEG:
        warns.append(Warning_("danger", "Diffuser flow separation",
            f"Equivalent cone half-angle {th:.1f} deg > {SEPARATION_ANGLE_DEG:.0f} deg. "
            "The boundary layer separates: pressure recovery collapses and the fan "
            "sees unsteady flow. Lengthen the diffuser or reduce its exit area."))
    elif th > CAUTION_ANGLE_DEG:
        warns.append(Warning_("caution", "Diffuser near stall",
            f"Equivalent cone half-angle {th:.1f} deg is close to the ~5 deg stall limit."))
    if g.A_out < g.A_ts:
        warns.append(Warning_("danger", "Diffuser is converging",
            "Exit area is smaller than the test section: the 'diffuser' accelerates the "
            "flow and wastes pressure. A diffuser must expand."))
    cr = g.contraction_ratio
    if cr < 1.0:
        warns.append(Warning_("danger", "Nozzle is diverging",
            "Settling area is smaller than the test section: the contraction would slow the flow."))
    elif cr < CR_MIN:
        warns.append(Warning_("caution", "Low contraction ratio",
            f"CR = {cr:.1f} < {CR_MIN:.0f}: the contraction does little to damp turbulence "
            "and non-uniformity from the settling section."))
    elif cr > CR_MAX:
        warns.append(Warning_("caution", "Very high contraction ratio",
            f"CR = {cr:.1f} > {CR_MAX:.0f}: diminishing flow-quality returns and a very "
            "large, expensive settling section (WTS-006 envelope is 13 x 13 ft)."))
    if g.contraction_profile == "linear" and g.contraction_wall_half_angle_deg > 15:
        warns.append(Warning_("caution", "Sharp contraction corners",
            f"Conical contraction with {g.contraction_wall_half_angle_deg:.0f} deg walls: "
            "the sudden change in wall slope creates local adverse pressure gradients "
            "at the inlet corner (separation risk not captured by the 1-D model)."))
    if math.sqrt(g.A_in) > 13 * 0.3048 + 1e-9:
        warns.append(Warning_("caution", "Exceeds tunnel envelope",
            "Settling section is wider than the 13 x 13 ft limit (WTS-006)."))
    if not (250 <= op.T_in <= 330):
        warns.append(Warning_("caution", "Unusual intake temperature",
            f"T = {op.T_in - 273.15:.0f} C is outside a normal ambient range for an "
            "open-circuit tunnel drawing room air."))
    if not (70e3 <= op.P_in <= 110e3):
        warns.append(Warning_("caution", "Unusual intake pressure",
            f"P = R T / v = {op.P_in / 1e3:.1f} kPa is far from atmospheric. Check the "
            "specific volume (room air ~ 0.84 m^3/kg)."))

    if sol.mdot <= 0.0:
        warns.append(Warning_("info", "Fan stopped", "No flow: all sections at intake conditions."))
        return p

    i1, i2, i3, i4 = sol.idx(1), sol.idx(2), sol.idx(3), sol.idx(4)
    V, P, T, rho, P0, T0, M = sol.V, sol.P, sol.T, sol.rho, sol.P0, sol.T0, sol.M

    p.mdot = sol.mdot
    p.V_in, p.V_ts, p.V_out = V[0], V[i2], V[i4]
    p.M_ts = M[i2]
    p.q_ts = 0.5 * rho[i2] * V[i2] ** 2
    p.Q_ts = sol.mdot / rho[i2]
    p.Re_ts = sol.Re[i2]

    # ---- nozzle: contraction inlet (1) -> test section entry (2) ---------
    p.nozzle_dP = P[i1] - P[i2]
    p.nozzle_dKE = 0.5 * (V[i2] ** 2 - V[i1] ** 2)
    p.nozzle_dh = CP_AIR * (T[i2] - T[i1])
    p.nozzle_dT = T[i2] - T[i1]
    # isentropic nozzle efficiency: actual exit KE / exit KE of an isentropic
    # expansion from the same inlet stagnation state to the same exit pressure
    T2s = T0[i1] * (P[i2] / P0[i1]) ** ((GAMMA - 1) / GAMMA)
    ke_s = CP_AIR * (T0[i1] - T2s)
    p.nozzle_eff = (0.5 * V[i2] ** 2) / ke_s if ke_s > 0 else 0.0

    # ---- diffuser: (3) -> exit (4) ---------------------------------------
    q3 = 0.5 * rho[i3] * V[i3] ** 2
    p.diffuser_dP = P[i4] - P[i3]
    p.diffuser_Cp = p.diffuser_dP / q3
    AR = g.diffuser_area_ratio
    p.diffuser_Cp_ideal = 1.0 - 1.0 / AR ** 2
    p.diffuser_eff = p.diffuser_Cp / p.diffuser_Cp_ideal if p.diffuser_Cp_ideal > 0 else 0.0
    p.diffuser_dKE = 0.5 * (V[i4] ** 2 - V[i3] ** 2)
    p.diffuser_dh = CP_AIR * (T[i4] - T[i3])
    p.diffuser_dT = T[i4] - T[i3]

    # ---- whole tunnel and fan --------------------------------------------
    p.P0_loss = P0[0] - P0[i4]
    q_out = 0.5 * rho[i4] * V[i4] ** 2
    # open-circuit tunnel: air enters at P0_in, leaves the fan as a jet at the
    # intake static pressure, so the fan supplies the losses + the exit dump.
    p.fan_dP = p.P0_loss + q_out
    p.fan_power_fluid = (sol.mdot / rho[i4]) * p.fan_dP
    p.fan_power_shaft = p.fan_power_fluid / op.fan_eff
    jet = 0.5 * rho[i2] * g.A_ts * V[i2] ** 3
    p.energy_ratio = jet / p.fan_power_fluid if p.fan_power_fluid > 0 else float("inf")
    p.K_total = p.fan_dP / p.q_ts
    p.loss_K = {k: v / p.q_ts for k, v in sol.loss_breakdown.items()}
    p.loss_K["exit_dump"] = q_out / p.q_ts

    # second law: S_gen = m_dot (s_out - s_in) - integral(dQ / T_boundary)
    ds = entropy_change(T[0], P[0], T[i4], P[i4])
    dQ = sol.Q_cum[1:] - sol.Q_cum[:-1]
    T_mid = 0.5 * (T[1:] + T[:-1])
    p.S_gen = sol.mdot * ds - float((dQ / T_mid).sum())
    p.exergy_destroyed = op.T_in * p.S_gen

    # ---- operating-limit warnings ----------------------------------------
    if p.Q_ts > DESIGN_FLOW_M3S * 1.0001:
        warns.append(Warning_("danger", "Above structural design flow",
            f"Q = {p.Q_ts:.1f} m^3/s exceeds the {DESIGN_FLOW_M3S:.0f} m^3/s the test "
            "section and diffuser are designed for (TSG-002, DIF-002)."))
    if p.M_ts > 0.7:
        warns.append(Warning_("danger", "High subsonic Mach number",
            f"M = {p.M_ts:.2f}: far beyond a low-speed tunnel; local supersonic pockets "
            "would form around a model."))
    elif p.M_ts > MACH_INCOMPRESSIBLE:
        warns.append(Warning_("caution", "Compressibility matters",
            f"M = {p.M_ts:.2f} > 0.3: density changes exceed ~4 %, so incompressible "
            "Bernoulli no longer applies (this solver remains compressible)."))
    if p.fan_power_shaft > fan_rating_W:
        warns.append(Warning_("danger", "Fan overload",
            f"Shaft power {p.fan_power_shaft / 1e3:.1f} kW exceeds the "
            f"{fan_rating_W / 1e3:.0f} kW fan rating."))
    if p.diffuser_Cp < 0:
        warns.append(Warning_("danger", "No pressure recovery",
            "Static pressure FALLS through the diffuser: losses exceed the ideal recovery."))
    if p.S_gen < -1e-9 * max(1.0, abs(sol.mdot * ds)):
        warns.append(Warning_("danger", "Second-law violation",
            "Negative entropy generation: inputs are physically inconsistent."))
    # plain Python floats for display / JSON
    for k, val in vars(p).items():
        if hasattr(val, "item"):
            setattr(p, k, float(val))
    p.loss_K = {k: float(v) for k, v in p.loss_K.items()}
    return p
