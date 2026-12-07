"""Validation tests for the thermodynamic engine (run: python -m pytest)."""
import math
import pytest

from physics.geometry import PDR_TUNNEL, FT, A_EXIT_PDR
from physics.properties import CP_AIR, R_AIR, GAMMA
from physics.solver import (solve, march, OperatingPoint, solve_subsonic_mach,
                            mass_flow_parameter, ChokedFlowError, InvalidInputError, MFP_MAX)
from physics.performance import evaluate
from physics import validation as val
from physics.losses import diffuser_expansion_coefficient
from game.missions import MISSIONS
from game.scoring import engineering_score


@pytest.fixture(params=["pdr", "short_wide_diffuser"])
def geom(request):
    """The PDR tunnel, plus a short, wide diffuser variant whose flow separates."""
    if request.param == "pdr":
        return PDR_TUNNEL
    return PDR_TUNNEL.with_changes(L_diff=4 * FT, A_out=3.0)


def test_pdr_geometry():
    g = PDR_TUNNEL
    assert g.contraction_ratio == pytest.approx(9.0)
    assert g.diffuser_wall_half_angle_deg == pytest.approx(2.5, abs=0.01)   # DIF-006
    assert g.L_diff == pytest.approx(11.45 * FT)                              # DIF-003
    assert g.D_out == pytest.approx(5 * FT)                                   # DIF-004 circle
    assert g.area(g.stations[4]) == pytest.approx(math.pi / 4 * (5 * FT) ** 2)
    assert g.area(g.stations[3]) == pytest.approx((4 * FT) ** 2)


def test_mach_solver_roundtrip():
    for M in [1e-4, 0.05, 0.3, 0.7, 0.95]:
        Ms, _ = solve_subsonic_mach(mass_flow_parameter(M))
        assert Ms == pytest.approx(M, rel=1e-10)
    with pytest.raises(ChokedFlowError):
        solve_subsonic_mach(MFP_MAX * 1.01)


@pytest.mark.parametrize("Q", [0.0, 8000.0, -8000.0])
def test_mass_and_energy_conservation(geom, Q):
    sol = solve(geom, OperatingPoint(Q_wall=Q))
    r = val.conservation_residuals(sol)
    assert r["mass"] < 1e-8
    assert r["energy"] < 1e-8
    assert r["overall_energy"] < 1e-8
    assert val.ideal_gas_residual(sol) < 1e-12


def test_second_law(geom):
    assert evaluate(solve(geom, OperatingPoint())).S_gen > 0


def test_isentropic_limit(geom):
    iso = val.isentropic_check(geom, OperatingPoint())
    assert iso["P0_variation"] < 1e-12
    assert abs(iso["S_gen"]) < 1e-6


def test_bernoulli_limit():
    b = val.bernoulli_check(PDR_TUNNEL, OperatingPoint(speed=10.0))
    assert abs(b["rel_diff"]) < 2 * b["expected_order"]


def test_target_speed_reached(geom):
    for V in [5.0, 27.5, 60.0]:
        sol = solve(geom, OperatingPoint(speed=V))
        assert sol.V[sol.idx(2)] == pytest.approx(V, rel=1e-8)


def test_design_point_flow():
    # 27.5 m/s in a 4x4 ft test section ~ 41 m^3/s (TSG-002)
    p = evaluate(solve(PDR_TUNNEL, OperatingPoint()))
    assert 40.0 < p.Q_ts < 41.0


def test_grid_convergence_second_order():
    rows, orders = val.grid_convergence(PDR_TUNNEL, OperatingPoint(), cells=(50, 100, 200, 400))
    assert all(1.6 < o < 2.6 for o in orders)
    assert rows[-2]["rel_error_vs_finest"] < 1e-4


def test_tolerance_independence():
    rows = val.tolerance_sensitivity(PDR_TUNNEL, OperatingPoint(), tols=(1e-8, 1e-10, 1e-12))
    ref = rows[-1]["P0_loss"]
    assert all(abs(r["P0_loss"] - ref) / ref < 1e-7 for r in rows)


def test_diffuser_area_derivative():
    import numpy as np
    g = PDR_TUNNEL
    x = np.linspace(g.stations[3] + 0.01, g.stations[4] - 0.01, 7)
    h = 1e-6
    fd = (g.area(x + h) - g.area(x - h)) / (2 * h)
    assert np.allclose(fd, g.dA_dx_diffuser(x), rtol=1e-5)


def test_diffuser_loss_continuous():
    for t in (1.5, 5.0):
        assert diffuser_expansion_coefficient(t - 1e-9) == pytest.approx(
            diffuser_expansion_coefficient(t + 1e-9), abs=1e-6)


def test_short_diffuser_separates_pdr_does_not():
    wa = [w.title for w in evaluate(solve(PDR_TUNNEL, OperatingPoint())).warnings]
    short = PDR_TUNNEL.with_changes(L_diff=2 * FT)
    wb = [w.title for w in evaluate(solve(short, OperatingPoint())).warnings]
    assert "Diffuser flow separation" not in wa
    assert "Diffuser flow separation" in wb


def test_nozzle_physics():
    p = evaluate(solve(PDR_TUNNEL, OperatingPoint()))
    assert p.nozzle_dP > 0 and p.nozzle_dT < 0          # pressure & T drop, V rises
    assert p.diffuser_dP > 0                            # diffuser recovers pressure
    assert p.diffuser_Cp < p.diffuser_Cp_ideal + 0.01
    assert p.nozzle_dh + p.nozzle_dKE == pytest.approx(0.0, abs=1e-6)  # adiabatic SFEE


def test_choked_and_invalid():
    with pytest.raises(ChokedFlowError):
        solve(PDR_TUNNEL, OperatingPoint(speed=400.0))
    with pytest.raises(InvalidInputError):
        solve(PDR_TUNNEL, OperatingPoint(T_in=-5.0))


def test_fan_off():
    sol = solve(PDR_TUNNEL, OperatingPoint(fan_on=False))
    assert sol.mdot == 0 and sol.V.max() == 0


def test_missions_are_winnable():
    """Each mission has at least one winning set of controls."""
    from ui.controls import DEFAULTS, build_case
    winners = {
        "m1": dict(speed=27.5),
        "m2": dict(speed=27.5),
        "m3": dict(A_out=1.70),
        "m4": dict(speed=27.0, A_in=(12 * FT) ** 2, A_out=A_EXIT_PDR),
        "m5": dict(speed=25.5, A_out=3.0, L_diff=5.0),
    }
    for m in MISSIONS:
        params = dict(DEFAULTS, **m.setup)
        params.update(winners[m.key])
        g, op = build_case(params)
        sol = solve(g, op)
        perf = evaluate(sol)
        crit = m.check(g, perf)
        assert all(c.passed for c in crit), (m.key, [(c.label, c.value) for c in crit if not c.passed])
        assert engineering_score(g, perf, val.conservation_residuals(sol)).total > 0
