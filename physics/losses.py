"""Total-pressure loss models.

Every loss is expressed as a drop in stagnation (total) pressure, which is
how irreversibility enters a steady adiabatic flow:

    dP0 = - K * q,     q = 1/2 rho V^2   (local dynamic pressure)

Sources
-------
* Diffuser expansion-loss coefficient k_e(theta): Eckert, Mort & Jope (1976),
  "Aerodynamic design guidelines and computer program for estimation of
  subsonic wind tunnel performance", NASA TN D-8243, as summarised in
  public wind-tunnel design notes.
* Skin friction: Darcy friction factor, laminar 64/Re or the Prandtl
  smooth-wall law 1/sqrt(f) = 2 log10(Re sqrt(f)) - 0.8 (solved iteratively).
* Screens: k = 1.3 (1 - beta) + ((1 - beta)/beta)^2  (high-Re screen law,
  also used by Eckert et al.). Honeycomb: k = 0.30 (assumed, typical value).
"""
import math

# ---- settling-section hardware (slides 24-28: 1 honeycomb + 2 mesh screens)
SCREEN_MESH_PER_M = 6 / 0.0254   # 6 x 6 mesh per inch
SCREEN_WIRE_D = 0.035 * 0.0254   # wire diameter [m] (assumed, typical for 6-mesh SS304)
N_SCREENS = 2
K_HONEYCOMB = 0.30


def screen_porosity(mesh_per_m=SCREEN_MESH_PER_M, wire_d=SCREEN_WIRE_D):
    """Open-area ratio beta of a square-woven screen."""
    return (1.0 - wire_d * mesh_per_m) ** 2


def screen_loss_coefficient(beta=None):
    """Loss coefficient of one screen (based on approach dynamic pressure)."""
    if beta is None:
        beta = screen_porosity()
    return 1.3 * (1.0 - beta) + ((1.0 - beta) / beta) ** 2


def settling_loss_coefficient():
    """Total loss coefficient of honeycomb + screens, based on settling-chamber q."""
    return K_HONEYCOMB + N_SCREENS * screen_loss_coefficient()


def friction_factor(Re):
    """Darcy friction factor for a smooth duct.

    Laminar (Re < 2300): f = 64/Re.  Turbulent: Prandtl universal law,
    solved by fixed-point iteration (converges in < 10 iterations).
    """
    if Re <= 0.0:
        return 0.0
    if Re < 2300.0:
        return 64.0 / Re
    f = 0.02
    for _ in range(50):
        f_new = (2.0 * math.log10(Re * math.sqrt(f)) - 0.8) ** -2
        if abs(f_new - f) < 1e-12:
            break
        f = f_new
    return f_new


def _ke_low(t):
    """Small-angle branch (theta < 1.5 deg), Eckert et al."""
    return 0.09623 - 0.004152 * t


def _ke_high(t):
    """Separated branch (theta > 5 deg), Eckert et al."""
    return -0.01322 + 0.05866 * t


def diffuser_expansion_coefficient(theta_deg):
    """Expansion-loss factor k_e as a function of the equivalent conical
    half-angle theta [deg].

    * theta < 1.5 deg and theta > 5 deg: linear fits of Eckert, Mort & Jope.
    * 1.5-5 deg: the 6th-order polynomial quoted in secondary sources is
      discontinuous with the two outer branches (it gives 0.75 at 5 deg vs
      0.28 from the outer fit), so we blend the two outer branches with a
      cubic Hermite spline that matches value AND slope at both ends.
      This keeps the loss model continuous, which the marching solver and
      the mission optimiser need.

    Above ~5 deg the boundary layer separates and the loss rises steeply.
    """
    t = max(theta_deg, 0.0)
    a, b = 1.5, 5.0
    if t < a:
        return _ke_low(t)
    if t > b:
        return _ke_high(t)
    # cubic Hermite blend on [a, b]
    h = b - a
    u = (t - a) / h
    y0, y1 = _ke_low(a), _ke_high(b)
    m0, m1 = -0.004152 * h, 0.05866 * h
    h00 = 2 * u**3 - 3 * u**2 + 1
    h10 = u**3 - 2 * u**2 + u
    h01 = -2 * u**3 + 3 * u**2
    h11 = u**3 - u**2
    return h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1


def diffuser_expansion_loss(theta_deg, area_ratio):
    """Expansion-loss coefficient based on diffuser-INLET dynamic pressure:
    K_ex = k_e(theta) * (1 - 1/AR)^2."""
    if area_ratio <= 1.0:
        return 0.0
    return diffuser_expansion_coefficient(theta_deg) * (1.0 - 1.0 / area_ratio) ** 2
