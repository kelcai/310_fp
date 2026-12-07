"""Mission definitions and checking.

A mission = briefing + starting setup + locked controls + objective checks.
Checks only read engineering results (Performance / geometry), so a mission
can only be won by operating the tunnel correctly.
"""
from dataclasses import dataclass, field
from typing import Callable

from physics.geometry import FT

ENVELOPE_LENGTH_M = 50 * FT    # WTS-006: tunnel shall not exceed 50 ft


@dataclass
class Criterion:
    label: str
    value: str
    passed: bool


@dataclass
class Mission:
    key: str
    title: str
    briefing: str
    lesson: str
    setup: dict                    # control values loaded when the mission starts
    locked: set                    # controls the player cannot change
    check: Callable                # (geom, perf) -> list[Criterion]
    hint: str = ""


def _no_danger(perf):
    d = [w.title for w in perf.warnings if w.level == "danger"]
    return Criterion("No danger warnings", ", ".join(d) if d else "none", not d)


def _no_warnings(perf):
    w = [w.title for w in perf.warnings if w.level in ("danger", "caution")]
    return Criterion("No caution or danger warnings", ", ".join(w) if w else "none", not w)


# ---------------------------------------------------------------------------
def _m1(geom, perf):
    return [
        Criterion("Test-section flow 40.5 - 41.0 m^3/s", f"{perf.Q_ts:.2f} m^3/s",
                  40.5 <= perf.Q_ts <= 41.0),
        Criterion("Fan shaft power within rating", f"{perf.fan_power_shaft/1e3:.1f} kW",
                  not any(w.title == "Fan overload" for w in perf.warnings)),
        _no_danger(perf),
    ]


def _m2(geom, perf):
    return [
        Criterion("Dynamic pressure q >= 425 Pa", f"{perf.q_ts:.0f} Pa", perf.q_ts >= 425),
        Criterion("Flow <= 41 m^3/s (structural limit)", f"{perf.Q_ts:.2f} m^3/s",
                  perf.Q_ts <= 41.0),
        _no_danger(perf),
    ]


def _m3(geom, perf):
    th = geom.diffuser_equiv_cone_half_angle_deg
    return [
        Criterion("Diffuser attached (cone half-angle <= 5 deg)", f"{th:.2f} deg", th <= 5.0),
        Criterion("Diffuser pressure recovery Cp >= 0.22", f"{perf.diffuser_Cp:.3f}",
                  perf.diffuser_Cp >= 0.22),
        Criterion("Test-section speed >= 25 m/s", f"{perf.V_ts:.1f} m/s", perf.V_ts >= 25),
    ]


def _m4(geom, perf):
    return [
        Criterion("Test-section speed 25 - 28 m/s", f"{perf.V_ts:.1f} m/s",
                  25 <= perf.V_ts <= 28),
        Criterion("Energy ratio >= 1.3", f"{perf.energy_ratio:.2f}", perf.energy_ratio >= 1.3),
        _no_warnings(perf),
    ]


def _m5(geom, perf):
    return [
        Criterion("Energy ratio >= 2.6", f"{perf.energy_ratio:.2f}", perf.energy_ratio >= 2.6),
        Criterion("Test-section speed >= 25 m/s", f"{perf.V_ts:.1f} m/s", perf.V_ts >= 25),
        Criterion("Total length <= 50 ft (WTS-006)", f"{geom.length/FT:.1f} ft",
                  geom.length <= ENVELOPE_LENGTH_M + 1e-9),
        _no_warnings(perf),
    ]


_STD = dict(T_C=20.0, v=0.8409, Q_kW=0.0, fan_eff=0.75, speed_mode="test_section",
            A_in=(12 * FT) ** 2, A_ts=(4 * FT) ** 2, A_out=(5 * FT) ** 2)

MISSIONS = [
    Mission(
        key="m1", title="1. Commissioning run",
        briefing="The tunnel is built to the PDR. Bring the fan up until the test "
                 "section carries its design flow of 41 m^3/s (TSG-002) without "
                 "overloading the fan.",
        lesson="Volumetric flow Q = A V. With A_ts = 1.486 m^2 the design flow needs "
               "about 27.6 m/s - and mass conservation forces the settling chamber "
               "air to move 9x slower (CR = 9).",
        setup=dict(_STD, speed=15.0),
        locked={"A_in", "A_ts", "A_out", "T_C", "v", "L_contr", "L_diff"},
        check=_m1, hint="Only the speed is unlocked. Watch the Q readout."),
    Mission(
        key="m2", title="2. Hot afternoon",
        briefing="The lab is at 35 C (v = 0.88 m^3/kg). Aerodynamic loads scale with "
                 "dynamic pressure q = 1/2 rho V^2, so the test plan needs q >= 425 Pa - "
                 "but the structure is still limited to 41 m^3/s.",
        lesson="Hot air is less dense (larger v), so you need more speed for the same q. "
               "That eats into the structural flow margin: q = Q^2 / (2 v A^2).",
        setup=dict(_STD, speed=20.0, T_C=35.0, v=0.88),
        locked={"A_in", "A_ts", "A_out", "T_C", "v", "L_contr", "L_diff"},
        check=_m2, hint="q rises with V^2 but Q only with V. Find the narrow window."),
    Mission(
        key="m3", title="3. Squeeze it in",
        briefing="The lab is too short for the full 11.45 ft diffuser, so it has been "
                 "cut to 2 ft. With the original 5 ft diameter outlet the walls now open at "
                 "~7 deg (equivalent cone) and the flow stalls. Resize the diffuser exit so the flow stays "
                 "attached but still recovers useful pressure.",
        lesson="Ideal recovery Cp_i = 1 - 1/AR^2 grows with area ratio, but a short "
               "diffuser with a large AR has a steep wall angle and separates "
               "(k_e jumps above 5 deg). The best design sits just under the stall angle.",
        setup=dict(_STD, speed=27.5, L_diff=round(2 * FT, 3)),
        locked={"A_in", "A_ts", "T_C", "v", "L_contr", "L_diff"},
        check=_m3, hint="Lower A_out until the separation warning clears; check Cp."),
    Mission(
        key="m4", title="4. Fix the inefficient tunnel",
        briefing="A previous team left this tunnel: undersized settling chamber, "
                 "oversized diffuser, overspeed fan. Identify every "
                 "inefficiency and correct it.",
        lesson="Each warning maps to a physical loss: separation (expansion loss), low "
               "CR (poor flow quality), overspeed (structural load, fan power ~ V^3).",
        setup=dict(_STD, speed=32.0, A_in=6.0, A_out=3.6),
        locked={"T_C", "v"},
        check=_m4, hint="Read the warnings panel - each one names the fix."),
    Mission(
        key="m5", title="5. Energy champion",
        briefing="Design the most efficient tunnel you can inside the 50 ft envelope: "
                 "energy ratio >= 2.6 at >= 25 m/s with zero warnings.",
        lesson="Fan power = Q (losses + exit dump). The exit dump q_out = q_ts / AR^2 "
               "usually dominates, so a bigger - but longer, still attached - diffuser "
               "is the best upgrade.",
        setup=dict(_STD, speed=26.0),
        locked={"T_C", "v"},
        check=_m5, hint="Open 'Advanced geometry' and trade diffuser length for exit area."),
]

MISSION_BY_KEY = {m.key: m for m in MISSIONS}
