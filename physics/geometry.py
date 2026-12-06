"""Wind-tunnel geometry: settling chamber -> contraction (nozzle) -> test
section -> diffuser, and the two selectable nozzle/diffuser shapes.

All four sections have square cross-sections in the PDR design
(the diffuser turns square -> circle internally; we use the equivalent
square side ``s = sqrt(A)`` everywhere, which keeps the area exact).

Default dimensions come from the Wind Tunnel PDR slides:
  * Settling section 12 ft x 12 ft, 2.4 ft long        (slide 25)
  * Test section     4 ft x 4 ft, 17 ft long           (TSG-010)
  * Diffuser         4x4 ft -> 5x5 ft over 11.45 ft,   (DIF-003/004)
                     2.5 deg wall half-angle           (DIF-006)
  * Contraction length is not given in the slides; we assume 12 ft
    (length ~ inlet height, a common contraction design rule).
"""
from dataclasses import dataclass, replace
import math
import numpy as np

FT = 0.3048  # m per ft

# Default PDR areas [m^2]
A_SETTLING_PDR = (12 * FT) ** 2
A_TEST_PDR = (4 * FT) ** 2
A_EXIT_PDR = (5 * FT) ** 2


@dataclass(frozen=True)
class TunnelGeometry:
    """Complete tunnel geometry. Areas in m^2, lengths in m."""
    name: str
    contraction_profile: str      # "quintic" (smooth) or "linear" (conical)
    A_in: float = A_SETTLING_PDR  # settling chamber / contraction inlet area
    A_ts: float = A_TEST_PDR      # test-section (nozzle throat) area
    A_out: float = A_EXIT_PDR     # diffuser exit area
    L_settle: float = 2.4 * FT
    L_contr: float = 12.0 * FT
    L_ts: float = 17.0 * FT
    L_diff: float = 11.45 * FT

    # ---- derived quantities -------------------------------------------
    @property
    def contraction_ratio(self):
        """Nozzle area ratio A_in / A_ts (PDR: 9)."""
        return self.A_in / self.A_ts

    @property
    def diffuser_area_ratio(self):
        """Diffuser area ratio A_out / A_ts (PDR: 1.5625)."""
        return self.A_out / self.A_ts

    @property
    def diffuser_wall_half_angle_deg(self):
        """Wall half-angle of the square diffuser (slide DIF-006 definition)."""
        ds = 0.5 * (math.sqrt(self.A_out) - math.sqrt(self.A_ts))
        return math.degrees(math.atan2(ds, self.L_diff))

    @property
    def diffuser_equiv_cone_half_angle_deg(self):
        """Half-angle of the conical diffuser with the same areas and length.
        This is the angle used by the diffuser-loss correlations."""
        dr = math.sqrt(self.A_out / math.pi) - math.sqrt(self.A_ts / math.pi)
        return math.degrees(math.atan2(dr, self.L_diff))

    @property
    def contraction_wall_half_angle_deg(self):
        """Mean wall half-angle of the contraction."""
        ds = 0.5 * (math.sqrt(self.A_in) - math.sqrt(self.A_ts))
        return math.degrees(math.atan2(ds, self.L_contr))

    @property
    def length(self):
        return self.L_settle + self.L_contr + self.L_ts + self.L_diff

    @property
    def stations(self):
        """x-locations [m] of section boundaries:
        0 inlet, 1 contraction start, 2 test-section start, 3 diffuser start, 4 exit."""
        x1 = self.L_settle
        x2 = x1 + self.L_contr
        x3 = x2 + self.L_ts
        return (0.0, x1, x2, x3, x3 + self.L_diff)

    # ---- profile ---------------------------------------------------------
    def side(self, x):
        """Equivalent square side s(x) [m] (vectorised)."""
        x = np.asarray(x, dtype=float)
        _, x1, x2, x3, x4 = self.stations
        s_in, s_ts, s_out = (math.sqrt(a) for a in (self.A_in, self.A_ts, self.A_out))
        s = np.empty_like(x)

        # settling chamber: constant
        s[x <= x1] = s_in
        # contraction
        m = (x > x1) & (x < x2)
        xi = (x[m] - x1) / self.L_contr
        if self.contraction_profile == "quintic":
            # 5th-order polynomial: zero slope AND zero curvature at both
            # ends -> no sudden wall-pressure gradient (no corner separation)
            f = 10 * xi**3 - 15 * xi**4 + 6 * xi**5
        else:
            # straight conical walls: sharp corners at both ends
            f = xi
        s[m] = s_in - (s_in - s_ts) * f
        # test section: constant
        s[(x >= x2) & (x <= x3)] = s_ts
        # diffuser: straight walls (constant half-angle)
        m = x > x3
        xi = np.clip((x[m] - x3) / self.L_diff, 0.0, 1.0)
        s[m] = s_ts + (s_out - s_ts) * xi
        return s

    def area(self, x):
        """Cross-section area A(x) [m^2]."""
        return self.side(x) ** 2

    def with_changes(self, **kw):
        return replace(self, **kw)


# ---------------------------------------------------------------------------
# The two shapes the player can pick from.
# ---------------------------------------------------------------------------
SHAPES = {
    "A": TunnelGeometry(
        name="Shape A - Smooth (PDR design)",
        contraction_profile="quintic",
        L_contr=12.0 * FT,
        L_diff=11.45 * FT,
    ),
    "B": TunnelGeometry(
        name="Shape B - Compact (short cone + short diffuser)",
        contraction_profile="linear",
        L_contr=6.0 * FT,
        L_diff=4.0 * FT,
    ),
}

SHAPE_BLURBS = {
    "A": "Smooth 5th-order polynomial contraction (12 ft) and a long 11.45 ft "
         "straight diffuser, matching the PDR (2.5 deg wall half-angle).",
    "B": "Straight conical contraction (6 ft) and a short 4 ft diffuser. "
         "Saves ~13 ft of floor space but the diffuser wall angle is ~7 deg "
         "(separation risk) and the cone has sharp corners.",
}
