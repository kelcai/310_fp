"""Physical and numerical validation of the SSSF solver.

Each check returns plain numbers so they can be shown in the app's
Validation page, asserted in ``tests/``, and quoted in the report.
"""
from dataclasses import replace
import math
import numpy as np

from .properties import CP_AIR, R_AIR, GAMMA
from .solver import solve, OperatingPoint
from .performance import evaluate


def conservation_residuals(sol):
    """Mass and energy residuals at every node.

    mass   : max |rho A V - m_dot| / m_dot
    energy : max |(h + V^2/2) - (h0_in + Q(x)/m_dot)| / (max V^2/2)
             i.e. the steady-flow energy equation with no shaft work
    overall: |m_dot (h0_out - h0_in) - Q_wall| / max(|Q_wall|, m_dot * KE_ts)
    """
    if sol.mdot <= 0:
        return dict(mass=0.0, energy=0.0, overall_energy=0.0)
    mass = np.abs(sol.rho * sol.A * sol.V - sol.mdot).max() / sol.mdot
    h0_local = CP_AIR * sol.T + 0.5 * sol.V ** 2
    h0_expected = CP_AIR * sol.T0[0] + sol.Q_cum / sol.mdot
    ke_scale = (0.5 * sol.V ** 2).max()
    energy = np.abs(h0_local - h0_expected).max() / ke_scale
    Edot_in = sol.mdot * h0_local[0]
    Edot_out = sol.mdot * h0_local[-1]
    scale = max(abs(sol.op.Q_wall), sol.mdot * ke_scale)
    overall = abs((Edot_out - Edot_in) - sol.op.Q_wall) / scale
    return dict(mass=float(mass), energy=float(energy), overall_energy=float(overall))


def ideal_gas_residual(sol):
    """max |P - rho R T| / P  (equation of state check)."""
    return float(np.abs(sol.P - sol.rho * R_AIR * sol.T).max() / sol.P.max())


def isentropic_check(geom, op):
    """With all losses OFF the flow must be isentropic: P0 and T0 constant,
    zero entropy generation, and the diffuser must reach Cp_ideal (to O(M^2))."""
    op0 = replace(op, include_losses=False, Q_wall=0.0, fan_on=True)
    sol = solve(geom, op0)
    perf = evaluate(sol)
    return dict(
        P0_variation=float((sol.P0.max() - sol.P0.min()) / sol.P0[0]),
        T0_variation=float((sol.T0.max() - sol.T0.min()) / sol.T0[0]),
        S_gen=perf.S_gen,
        Cp=perf.diffuser_Cp,
        Cp_ideal=perf.diffuser_Cp_ideal,
    )


def bernoulli_check(geom, op):
    """Low-Mach consistency: the compressible lossless nozzle pressure drop
    should approach the incompressible Bernoulli result
        P1 - P2 = 1/2 rho1 (V2^2 - V1^2)
    with a relative difference of order M^2/4."""
    op0 = replace(op, include_losses=False, Q_wall=0.0, fan_on=True)
    sol = solve(geom, op0)
    a, b = sol.at(1), sol.at(2)
    dp_comp = a["P"] - b["P"]
    dp_bern = 0.5 * a["rho"] * (b["V"] ** 2 - a["V"] ** 2)
    return dict(dp_compressible=dp_comp, dp_bernoulli=dp_bern,
                rel_diff=(dp_comp - dp_bern) / dp_bern, M_ts=float(b["M"]),
                expected_order=float(b["M"]) ** 2 / 4)


def grid_convergence(geom, op, cells=(25, 50, 100, 200, 400, 800)):
    """Total-pressure loss and fan power on successively refined grids, plus
    the observed order of accuracy p = log2(e_coarse / e_fine)."""
    rows = []
    for n in cells:
        sol = solve(geom, op, n_cells=n)
        perf = evaluate(sol)
        rows.append(dict(cells=n, P0_loss=perf.P0_loss, fan_power=perf.fan_power_shaft,
                         Cp=perf.diffuser_Cp, V_ts=perf.V_ts))
    ref = rows[-1]["P0_loss"]
    for r in rows:
        r["rel_error_vs_finest"] = abs(r["P0_loss"] - ref) / ref if ref else 0.0
    orders = []
    for k in range(len(rows) - 2):
        e1 = abs(rows[k]["P0_loss"] - rows[k + 1]["P0_loss"])
        e2 = abs(rows[k + 1]["P0_loss"] - rows[k + 2]["P0_loss"])
        orders.append(math.log2(e1 / e2) if e2 > 0 and e1 > 0 else float("nan"))
    return rows, orders


def tolerance_sensitivity(geom, op, tols=(1e-4, 1e-6, 1e-8, 1e-10, 1e-12)):
    """Results must not depend on the Newton tolerance once it is tight."""
    rows = []
    for t in tols:
        sol = solve(geom, op, tol=t, outer_tol=max(t, 1e-12))
        perf = evaluate(sol)
        rows.append(dict(tol=t, P0_loss=perf.P0_loss, V_ts=perf.V_ts,
                         fan_power=perf.fan_power_shaft, newton_iters=sol.newton_iters,
                         outer_iters=sol.outer_iters))
    return rows


def run_all(geom, op):
    """Convenience bundle used by the app."""
    sol = solve(geom, op)
    perf = evaluate(sol)
    res = conservation_residuals(sol)
    return dict(
        residuals=res,
        eos=ideal_gas_residual(sol),
        second_law_S_gen=perf.S_gen,
        isentropic=isentropic_check(geom, op),
        bernoulli=bernoulli_check(geom, op),
        grid=grid_convergence(geom, op),
        tolerance=tolerance_sensitivity(geom, op),
    )
