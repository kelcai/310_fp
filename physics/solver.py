"""Steady-state steady-flow (SSSF) solver for the nozzle + diffuser tunnel.

Governing equations (1-D, steady, per unit mass flow)
-----------------------------------------------------
Mass:      m_dot = rho(x) A(x) V(x) = const
Energy:    h0(x) = h + V^2/2 = h0_in + Q(x)/m_dot      (no shaft work inside)
Momentum/  dP0/dx = -(f/D_h) q                    wall friction
2nd law:          - K_set q_set / L_set           honeycomb + screens
                  - K_ex q_d (dA/dx)/(A_out-A_ts) diffuser expansion loss
                  - P0 (gamma M^2 / 2) dT0/T0     Rayleigh heating loss
Ideal gas: P = rho R T,  constant cp.

Numerical method
----------------
1. At each node the local Mach number is found from the compressible
   mass-flow function

        m_dot sqrt(R T0) / (A P0 sqrt(gamma)) = M (1 + (gamma-1)/2 M^2)^(-(gamma+1)/(2(gamma-1)))

   using Newton's method with a bisection safeguard on the subsonic
   branch 0 < M < 1 (the flow is choked if no subsonic root exists).
2. P0(x) and T0(x) are marched from inlet to exit with Heun's
   (2nd-order predictor-corrector) method.
3. If the player specifies a TEST-SECTION speed instead of an inlet speed,
   the mass flow is found by an outer Illinois (safeguarded regula-falsi)
   root search on V_ts(m_dot) - V_target = 0.

Because static properties are recovered from (P0, T0, M) with exact
isentropic relations, mass and energy conservation hold to the solver
tolerance at every node; ``physics.validation`` checks this.
"""
from dataclasses import dataclass, field
import math
import numpy as np

from .properties import (R_AIR, CP_AIR, GAMMA, pressure_from_Tv, density,
                         speed_of_sound, viscosity, stagnation_P)
from .losses import friction_factor, settling_loss_coefficient, diffuser_expansion_loss
from .geometry import TunnelGeometry

_G1 = (GAMMA - 1.0) / 2.0
_EXP_MFP = -(GAMMA + 1.0) / (2.0 * (GAMMA - 1.0))
MFP_MAX = (1.0 + _G1) ** _EXP_MFP   # value of the mass-flow function at M = 1


class ChokedFlowError(RuntimeError):
    """Raised when the requested mass flow cannot pass the minimum area
    subsonically (M would have to exceed 1)."""


class InvalidInputError(ValueError):
    """Raised for physically invalid inputs (negative T, v, area...)."""


@dataclass
class OperatingPoint:
    """Player-controlled operating conditions."""
    T_in: float = 293.15        # K, static temperature entering the settling section
    v_in: float = 0.8409        # m^3/kg, specific volume entering (sets P_in = R T / v)
    speed: float = 27.5         # m/s
    speed_mode: str = "test_section"  # "test_section" or "inlet"
    Q_wall: float = 0.0         # W, net heat added to the air through the walls
    fan_eff: float = 0.75       # fan total-to-total efficiency
    fan_on: bool = True
    include_losses: bool = True  # False -> ideal isentropic nozzle/diffuser

    @property
    def P_in(self):
        return pressure_from_Tv(self.T_in, self.v_in)


@dataclass
class FlowSolution:
    """Axial distributions and bookkeeping returned by :func:`solve`."""
    geom: TunnelGeometry
    op: OperatingPoint
    mdot: float
    x: np.ndarray
    A: np.ndarray
    s: np.ndarray
    M: np.ndarray
    V: np.ndarray
    T: np.ndarray
    P: np.ndarray
    rho: np.ndarray
    P0: np.ndarray
    T0: np.ndarray
    Re: np.ndarray
    Q_cum: np.ndarray                 # cumulative heat added up to x [W]
    loss_breakdown: dict = field(default_factory=dict)  # Pa of P0 lost per mechanism
    newton_iters: int = 0
    outer_iters: int = 0
    n_cells: int = 0
    tol: float = 1e-10

    # convenience ------------------------------------------------------
    @property
    def v(self):
        return 1.0 / self.rho

    @property
    def q(self):
        return 0.5 * self.rho * self.V ** 2

    @property
    def h(self):
        return CP_AIR * self.T

    @property
    def ke(self):
        return 0.5 * self.V ** 2

    def idx(self, station):
        """Grid index of a section boundary (0 inlet ... 4 exit)."""
        return int(np.argmin(np.abs(self.x - self.geom.stations[station])))

    def at(self, station):
        """Dictionary of properties at a station index (0-4)."""
        i = self.idx(station)
        return dict(x=self.x[i], A=self.A[i], V=self.V[i], T=self.T[i], P=self.P[i],
                    rho=self.rho[i], v=1.0 / self.rho[i], M=self.M[i],
                    P0=self.P0[i], T0=self.T0[i], q=0.5 * self.rho[i] * self.V[i] ** 2)


# ---------------------------------------------------------------------------
def mass_flow_parameter(M):
    """Compressible mass-flow function  m_dot sqrt(R T0) / (A P0 sqrt(gamma))."""
    return M * (1.0 + _G1 * M * M) ** _EXP_MFP


def _dmfp_dM(M):
    base = 1.0 + _G1 * M * M
    return base ** _EXP_MFP + M * _EXP_MFP * base ** (_EXP_MFP - 1.0) * 2.0 * _G1 * M


def solve_subsonic_mach(target, M_guess=0.1, tol=1e-12, max_iter=60):
    """Solve mass_flow_parameter(M) = target for 0 <= M < 1.

    Newton iteration safeguarded by a shrinking bisection bracket, so it
    always converges if a subsonic root exists. Returns (M, iterations).
    """
    if target < 0:
        raise InvalidInputError("negative mass flow")
    if target == 0.0:
        return 0.0, 0
    if target > MFP_MAX * (1 - 1e-12):
        raise ChokedFlowError(
            "Flow is choked: the requested mass flow needs M > 1 at the smallest area.")
    lo, hi = 0.0, 1.0
    M = min(max(M_guess, 1e-6), 0.999)
    for it in range(1, max_iter + 1):
        g = mass_flow_parameter(M) - target
        # update bracket (g is increasing on the subsonic branch)
        if g > 0:
            hi = M
        else:
            lo = M
        dM = g / _dmfp_dM(M)
        M_new = M - dM
        if not (lo < M_new < hi):           # Newton left the bracket -> bisect
            M_new = 0.5 * (lo + hi)
        if abs(M_new - M) < tol * max(1.0, M):
            return M_new, it
        M = M_new
    return M, max_iter


# ---------------------------------------------------------------------------
def _grid(geom, n_cells):
    """Uniform grid that also contains every section boundary exactly."""
    base = np.linspace(0.0, geom.length, n_cells + 1)
    return np.unique(np.concatenate([base, np.array(geom.stations)]))


def _validate(geom, op):
    if op.T_in <= 0:
        raise InvalidInputError("Temperature must be above absolute zero.")
    if op.v_in <= 0:
        raise InvalidInputError("Specific volume must be positive.")
    if min(geom.A_in, geom.A_ts, geom.A_out) <= 0:
        raise InvalidInputError("All areas must be positive.")
    if op.speed < 0:
        raise InvalidInputError("Speed must be non-negative.")
    if not (0.05 <= op.fan_eff <= 1.0):
        raise InvalidInputError("Fan efficiency must be between 5 % and 100 %.")


def march(geom, op, mdot, n_cells=400, tol=1e-12):
    """March P0, T0 through the tunnel for a GIVEN mass flow [kg/s]."""
    _validate(geom, op)
    x = _grid(geom, n_cells)
    n = len(x)
    s = geom.side(x)
    A = s * s
    _, x1, x2, x3, x4 = geom.stations
    L = geom.length

    # --- inlet state from the player's (T, v, V_in) ----------------------
    P1 = op.P_in
    T1 = op.T_in
    rho1 = density(P1, T1)
    V1 = mdot / (rho1 * A[0])
    M1 = V1 / speed_of_sound(T1)
    if M1 >= 1.0:
        raise ChokedFlowError("Inlet flow would be supersonic.")
    T0_in = T1 + V1 * V1 / (2 * CP_AIR)
    P0_in = stagnation_P(P1, M1)

    K_set = settling_loss_coefficient() if op.include_losses else 0.0
    q_set = 0.5 * rho1 * V1 * V1
    K_ex = diffuser_expansion_loss(geom.diffuser_equiv_cone_half_angle_deg,
                                   geom.diffuser_area_ratio) if op.include_losses else 0.0
    dA_diff = geom.A_out - geom.A_ts
    q_diff_in = None                      # filled in when the march reaches x3
    qdot_per_m = op.Q_wall / L            # uniform wall heat flux per unit length

    P0 = np.empty(n); T0 = np.empty(n); M = np.empty(n); Re = np.empty(n)
    P0[0], T0[0] = P0_in, T0_in
    losses = dict(settling=0.0, friction_contraction=0.0, friction_test=0.0,
                  friction_diffuser=0.0, diffuser_expansion=0.0, heating=0.0)
    newton_total = 0

    def local_state(i, P0_i, T0_i, M_guess):
        """Mach and statics at node i from (P0, T0)."""
        nonlocal newton_total
        target = mdot * math.sqrt(R_AIR * T0_i) / (A[i] * P0_i * math.sqrt(GAMMA))
        Mi, it = solve_subsonic_mach(target, M_guess, tol)
        newton_total += it
        Ti = T0_i / (1 + _G1 * Mi * Mi)
        Vi = Mi * speed_of_sound(Ti)
        Pi = P0_i / (1 + _G1 * Mi * Mi) ** (GAMMA / (GAMMA - 1))
        rhoi = Pi / (R_AIR * Ti)
        return Mi, Ti, Vi, Pi, rhoi

    def slopes(i, xi, P0_i, T0_i, Mi, Ti, Vi, rhoi):
        """dP0/dx split by mechanism, and dT0/dx, at node i."""
        q = 0.5 * rhoi * Vi * Vi
        mech = dict.fromkeys(losses, 0.0)
        if op.include_losses and Vi > 0:
            Dh = s[i]                          # hydraulic diameter of a square
            Rei = rhoi * Vi * Dh / viscosity(Ti)
            f = friction_factor(Rei)
            dpf = -f / Dh * q
            if xi < x2:
                if xi < x1:
                    mech["settling"] = -K_set * q_set / geom.L_settle
                else:
                    mech["friction_contraction"] = dpf
            elif xi < x3:
                mech["friction_test"] = dpf
            else:
                mech["friction_diffuser"] = dpf
                if dA_diff > 0 and q_diff_in is not None:
                    # dA/dx of the diffuser wall at this node
                    s_ts, s_out = math.sqrt(geom.A_ts), math.sqrt(geom.A_out)
                    dAdx = 2 * s[i] * (s_out - s_ts) / geom.L_diff
                    mech["diffuser_expansion"] = -K_ex * q_diff_in * dAdx / dA_diff
        dT0 = qdot_per_m / (mdot * CP_AIR) if mdot > 0 else 0.0
        # Rayleigh-line total-pressure change due to heat addition
        mech["heating"] = -P0_i * GAMMA * Mi * Mi / 2 * dT0 / T0_i
        return mech, dT0

    Mi, Ti, Vi, Pi, rhoi = local_state(0, P0[0], T0[0], 0.01)
    M[0] = Mi
    Re[0] = rhoi * Vi * s[0] / viscosity(Ti)
    for i in range(n - 1):
        dx = x[i + 1] - x[i]
        if q_diff_in is None and x[i] >= x3 - 1e-12:
            q_diff_in = 0.5 * rhoi * Vi * Vi
        mech_a, dT0_a = slopes(i, x[i], P0[i], T0[i], Mi, Ti, Vi, rhoi)
        dP0_a = sum(mech_a.values())
        # predictor (Euler)
        P0_p = P0[i] + dx * dP0_a
        T0_p = T0[i] + dx * dT0_a
        Mp, Tp, Vp, Pp, rhop = local_state(i + 1, P0_p, T0_p, Mi)
        # corrector: evaluate slope at the end of the step but attribute the
        # section by the cell mid-point so each cell belongs to one section
        xm = 0.5 * (x[i] + x[i + 1])
        mech_a, _ = slopes(i, xm, P0[i], T0[i], Mi, Ti, Vi, rhoi)
        mech_b, dT0_b = slopes(i + 1, xm, P0_p, T0_p, Mp, Tp, Vp, rhop)
        for k in losses:
            losses[k] -= 0.5 * dx * (mech_a[k] + mech_b[k])
        P0[i + 1] = P0[i] + 0.5 * dx * (sum(mech_a.values()) + sum(mech_b.values()))
        T0[i + 1] = T0[i] + 0.5 * dx * (dT0_a + dT0_b)
        if P0[i + 1] <= 0:
            raise InvalidInputError("Total pressure dropped to zero: losses too large.")
        Mi, Ti, Vi, Pi, rhoi = local_state(i + 1, P0[i + 1], T0[i + 1], Mp)
        M[i + 1] = Mi
        Re[i + 1] = rhoi * Vi * s[i + 1] / viscosity(Ti)

    T = T0 / (1 + _G1 * M * M)
    P = P0 / (1 + _G1 * M * M) ** (GAMMA / (GAMMA - 1))
    rho = P / (R_AIR * T)
    V = M * np.sqrt(GAMMA * R_AIR * T)
    Q_cum = qdot_per_m * x
    return FlowSolution(geom=geom, op=op, mdot=mdot, x=x, A=A, s=s, M=M, V=V, T=T,
                        P=P, rho=rho, P0=P0, T0=T0, Re=Re, Q_cum=Q_cum,
                        loss_breakdown=losses, newton_iters=newton_total,
                        n_cells=n - 1, tol=tol)


def _zero_flow(geom, op, n_cells):
    """Fan stopped: quiescent air at the inlet state everywhere."""
    x = _grid(geom, n_cells)
    s = geom.side(x)
    n = len(x)
    T = np.full(n, op.T_in)
    P = np.full(n, op.P_in)
    z = np.zeros(n)
    return FlowSolution(geom=geom, op=op, mdot=0.0, x=x, A=s * s, s=s, M=z, V=z.copy(),
                        T=T, P=P, rho=P / (R_AIR * T), P0=P.copy(), T0=T.copy(),
                        Re=z.copy(), Q_cum=z.copy(),
                        loss_breakdown=dict(settling=0.0, friction_contraction=0.0,
                                            friction_test=0.0, friction_diffuser=0.0,
                                            diffuser_expansion=0.0, heating=0.0),
                        n_cells=n - 1)


def solve(geom, op, n_cells=400, tol=1e-12, outer_tol=1e-10):
    """Solve the tunnel for the player's operating point.

    ``op.speed_mode == "inlet"``        -> op.speed is V at the settling inlet.
    ``op.speed_mode == "test_section"`` -> op.speed is the target test-section
                                           speed; m_dot is found iteratively.
    """
    _validate(geom, op)
    if not op.fan_on or op.speed == 0.0:
        return _zero_flow(geom, op, n_cells)

    rho1 = density(op.P_in, op.T_in)
    if op.speed_mode == "inlet":
        return march(geom, op, rho1 * geom.A_in * op.speed, n_cells, tol)

    # ---- outer root search on m_dot so that V(test-section entry) = target
    target = op.speed

    def resid(mdot):
        sol = march(geom, op, mdot, n_cells, tol)
        return sol.V[sol.idx(2)] - target, sol

    a = 0.0
    fa = -target
    b = rho1 * geom.A_ts * target          # incompressible first guess
    try:
        fb, sol_b = resid(b)
    except ChokedFlowError:
        fb, sol_b = None, None
    # make sure [a, b] brackets the root (expand b, or shrink it if choked)
    for _ in range(60):
        if fb is not None and fb >= 0:
            break
        if fb is None:
            b = 0.5 * (a + b)
        else:
            a, fa = b, fb
            b *= 1.25
        try:
            fb, sol_b = resid(b)
        except ChokedFlowError:
            fb = None
    else:
        raise ChokedFlowError("Target test-section speed cannot be reached subsonically.")

    # Illinois (modified regula-falsi): super-linear, never leaves the bracket
    side = 0
    sol = sol_b
    for it in range(1, 100):
        c = (a * fb - b * fa) / (fb - fa)
        fc, sol = resid(c)
        if abs(fc) < outer_tol * max(target, 1.0):
            sol.outer_iters = it
            return sol
        if fc * fb > 0:
            b, fb = c, fc
            if side == -1:
                fa *= 0.5
            side = -1
        else:
            a, fa = c, fc
            if side == +1:
                fb *= 0.5
            side = +1
    sol.outer_iters = it
    return sol
