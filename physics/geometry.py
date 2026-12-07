"""Wind-tunnel geometry: settling chamber -> contraction (nozzle) -> test
section -> diffuser, as laid out in the Wind Tunnel PDR.

The settling chamber, contraction and test section are square. The diffuser
turns the 4x4 ft square into a 5 ft diameter circle (DIF-004): its wall
height h(x) grows linearly from 4 ft to 5 ft (constant 2.5 deg half-angle) while
the cross-section blends from a square (A = h^2) to a circle (A = pi h^2 / 4):

    A(x) = h(x)^2 * [1 - (1 - pi/4) * xi],    xi = (x - x_diffuser) / L_diff

which is exact at both ends. The hydraulic diameter is taken as h(x)
(exact for both the square, D_h = side, and the circle, D_h = D).

Default dimensions come from the Wind Tunnel PDR slides:
  * Settling section 12 ft x 12 ft, 2.4 ft long        (slide 25)
  * Test section     4 ft x 4 ft, 17 ft long           (TSG-010)
  * Diffuser         4x4 ft square -> 5 ft diameter    (DIF-003/004)
                     circle over 11.45 ft,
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
A_EXIT_PDR = math.pi / 4 * (5 * FT) ** 2   # 5 ft diameter circle


@dataclass(frozen=True)
class TunnelGeometry:
    """Complete tunnel geometry. Areas in m^2, lengths in m."""
    name: str = "PDR wind tunnel"
    A_in: float = A_SETTLING_PDR  # settling chamber / contraction inlet area
    A_ts: float = A_TEST_PDR      # test-section (nozzle throat) area
    A_out: float = A_EXIT_PDR     # diffuser exit area (circular outlet)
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
    def D_out(self):
        """Diameter of the circular diffuser outlet [m]."""
        return math.sqrt(4.0 * self.A_out / math.pi)

    @property
    def diffuser_wall_half_angle_deg(self):
        """Wall half-angle from the 4 ft square side to the 5 ft circle diameter
        (slide DIF-006 definition: atan(0.5 ft / 11.45 ft) = 2.5 deg)."""
        dh = 0.5 * (self.D_out - math.sqrt(self.A_ts))
        return math.degrees(math.atan2(dh, self.L_diff))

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
    def _diffuser_xi(self, x):
        _, _, _, x3, _ = self.stations
        return np.clip((np.asarray(x, dtype=float) - x3) / self.L_diff, 0.0, 1.0)

    def side(self, x):
        """Wall height h(x) [m]: square side upstream, then the diffuser
        height growing linearly to the outlet diameter (vectorised)."""
        x = np.asarray(x, dtype=float)
        _, x1, x2, x3, x4 = self.stations
        s_in, s_ts = math.sqrt(self.A_in), math.sqrt(self.A_ts)
        s = np.empty_like(x)

        # settling chamber: constant
        s[x <= x1] = s_in
        # contraction
        m = (x > x1) & (x < x2)
        xi = (x[m] - x1) / self.L_contr
        # 5th-order polynomial: zero slope AND zero curvature at both
        # ends -> no sudden wall-pressure gradient (no corner separation)
        f = 10 * xi**3 - 15 * xi**4 + 6 * xi**5
        s[m] = s_in - (s_in - s_ts) * f
        # test section: constant
        s[(x >= x2) & (x <= x3)] = s_ts
        # diffuser: straight walls from the square side to the outlet diameter
        m = x > x3
        s[m] = s_ts + (self.D_out - s_ts) * self._diffuser_xi(x[m])
        return s

    def area(self, x):
        """Cross-section area A(x) [m^2] (square, blending to a circle in the diffuser)."""
        h = self.side(x)
        return h * h * (1.0 - (1.0 - math.pi / 4.0) * self._diffuser_xi(x))

    def dA_dx_diffuser(self, x):
        """dA/dx inside the diffuser [m] (product rule on A = h^2 c(xi))."""
        h = self.side(x)
        xi = self._diffuser_xi(x)
        k = 1.0 - math.pi / 4.0
        dh = (self.D_out - math.sqrt(self.A_ts)) / self.L_diff
        return 2 * h * dh * (1 - k * xi) - h * h * k / self.L_diff

    def with_changes(self, **kw):
        return replace(self, **kw)


# ---------------------------------------------------------------------------
# The tunnel simulated by the app (dimensions above are its defaults).
# ---------------------------------------------------------------------------
PDR_TUNNEL = TunnelGeometry()

GEOMETRY_BLURB = ("Smooth 5th-order polynomial contraction (12 ft) and an 11.45 ft straight "
                  "diffuser from the 4x4 ft square to a 5 ft diameter circle, matching the PDR "
                  "(2.5 deg wall half-angle).")
