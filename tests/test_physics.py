"""Validation tests for the thermodynamic engine (run: python -m pytest)."""
import math
import pytest

from physics.geometry import SHAPES, FT
from physics.properties import CP_AIR, R_AIR, GAMMA
from physics.solver import (solve, march, OperatingPoint, solve_subsonic_mach,
                            mass_flow_parameter, ChokedFlowError, InvalidInputError, MFP_MAX)
from physics.performance import evaluate
from physics import validation as val
from physics.losses import diffuser_expansion_coefficient
from game.missions import MISSIONS
from game.scoring import engineering_score


@pytest.fixture(params=["A", "B"])
def geom(request):
    return SHAPES[request.param]


def test_pdr_geometry():
    g = SHAPES["A"]
    assert g.contraction_ratio == pytest.approx(9.0)
    assert g.diffuser_wall_half_angle_deg == pytest.approx(2.5, abs=0.01)   # DIF-006
    assert g.L_diff == pytest.approx(11.45 * FT)                              # DIF-003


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
    b = val.bernoulli_check(SHAPES["A"], OperatingPoint(speed=10.0))
    assert abs(b["rel_diff"]) < 2 * b["expected_order"]


def test_target_speed_reached(geom):
    for V in [5.0, 27.5, 60.0]:
        sol = solve(geom, OperatingPoint(speed=V))
        assert sol.V[sol.idx(2)] == pytest.approx(V, rel=1e-8)


def test_design_point_flow():
    # 27.5 m/s in a 4x4 ft test section ~ 41 m^3/s (TSG-002)
    p = evaluate(solve(SHAPES["A"], OperatingPoint()))
    assert 40.0 < p.Q_ts < 41.0


def test_grid_convergence_second_order():
    rows, orders = val.grid_convergence(SHAPES["A"], OperatingPoint(), cells=(50, 100, 200, 400))
    assert all(1.6 < o < 2.6 for o in orders)
    assert rows[-2]["rel_error_vs_finest"] < 1e-4


def test_tolerance_independence():
    rows = val.tolerance_sensitivity(SHAPES["A"], OperatingPoint(), tols=(1e-8, 1e-10, 1e-12))
    ref = rows[-1]["P0_loss"]
    assert all(abs(r["P0_loss"] - ref) / ref < 1e-7 for r in rows)


def test_diffuser_loss_continuous():
    for t in (1.5, 5.0):
        assert diffuser_expansion_coefficient(t - 1e-9) == pytest.approx(
            diffuser_expansion_coefficient(t + 1e-9), abs=1e-6)


def test_shape_b_separates_shape_a_does_not():
    wa = [w.title for w in evaluate(solve(SHAPES["A"], OperatingPoint())).warnings]
    wb = [w.title for w in evaluate(solve(SHAPES["B"], OperatingPoint())).warnings]
    assert "Diffuser flow separation" not in wa
    assert "Diffuser flow separation" in wb


def test_nozzle_physics():
    p = evaluate(solve(SHAPES["A"], OperatingPoint()))
    assert p.nozzle_dP > 0 and p.nozzle_dT < 0          # pressure & T drop, V rises
    assert p.diffuser_dP > 0                            # diffuser recovers pressure
    assert p.diffuser_Cp < p.diffuser_Cp_ideal + 0.01
    assert p.nozzle_dh + p.nozzle_dKE == pytest.approx(0.0, abs=1e-6)  # adiabatic SFEE


def test_choked_and_invalid():
    with pytest.raises(ChokedFlowError):
        solve(SHAPES["A"], OperatingPoint(speed=400.0))
    with pytest.raises(InvalidInputError):
        solve(SHAPES["A"], OperatingPoint(T_in=-5.0))


def test_fan_off():
    sol = solve(SHAPES["A"], OperatingPoint(fan_on=False))
    assert sol.mdot == 0 and sol.V.max() == 0


def test_missions_are_winnable():
    """Each mission has at least one winning set of controls."""
    from ui.controls import DEFAULTS, build_case
    winners = {
        "m1": dict(speed=27.5),
        "m2": dict(speed=27.5),
        "m3": dict(A_out=1.95),
        "m4": dict(shape="A", speed=27.0, A_in=(12 * FT) ** 2, A_out=(5 * FT) ** 2,
                   L_contr=SHAPES["A"].L_contr, L_diff=SHAPES["A"].L_diff),
        "m5": dict(speed=25.5, A_out=3.0, L_diff=5.0),
    }
    for m in MISSIONS:
        sh = SHAPES[m.setup["shape"]]
        params = dict(DEFAULTS, L_contr=sh.L_contr, L_diff=sh.L_diff, **m.setup)
        params.update(winners[m.key])
        g, op = build_case(params)
        sol = solve(g, op)
        perf = evaluate(sol)
        crit = m.check(g, perf)
        assert all(c.passed for c in crit), (m.key, [(c.label, c.value) for c in crit if not c.passed])
        assert engineering_score(g, perf, val.conservation_residuals(sol)).total > 0
