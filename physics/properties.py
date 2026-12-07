"""Ideal-gas property model for dry air.

Assumptions
-----------
* Air behaves as an ideal gas:  P v = R T.
* Constant specific heats (cold-air-standard), evaluated near 300 K.
  Over the 250-350 K range of this tunnel cp varies by < 0.5 %.
* Dynamic viscosity from Sutherland's law (only used for Reynolds number
  and skin friction).
"""
import math

R_AIR = 287.05          # J/(kg K)  specific gas constant of air
GAMMA = 1.4             # cp/cv
# cp is DERIVED from R and gamma (cp = gamma R / (gamma - 1) = 1004.7 J/kg K)
# so that the ideal-gas, isentropic and energy relations are exactly
# consistent with each other (a rounded 1005 would leave a small
# artificial entropy change in an isentropic flow).
CP_AIR = GAMMA * R_AIR / (GAMMA - 1.0)
CV_AIR = CP_AIR / GAMMA  # J/(kg K)

# Sutherland constants for air
_MU_REF = 1.716e-5      # Pa s at T_REF
_T_REF = 273.15         # K
_S_SUTH = 110.4         # K


def pressure_from_Tv(T, v):
    """Ideal-gas pressure [Pa] from temperature [K] and specific volume [m^3/kg]."""
    return R_AIR * T / v


def density(P, T):
    """Ideal-gas density [kg/m^3]."""
    return P / (R_AIR * T)


def speed_of_sound(T):
    """a = sqrt(gamma R T) [m/s]."""
    return math.sqrt(GAMMA * R_AIR * T)


def viscosity(T):
    """Dynamic viscosity of air [Pa s] from Sutherland's law."""
    return _MU_REF * (T / _T_REF) ** 1.5 * (_T_REF + _S_SUTH) / (T + _S_SUTH)


def enthalpy(T):
    """Specific enthalpy [J/kg] relative to 0 K (constant cp)."""
    return CP_AIR * T


def entropy_change(T1, P1, T2, P2):
    """s2 - s1 [J/(kg K)] for an ideal gas with constant cp."""
    return CP_AIR * math.log(T2 / T1) - R_AIR * math.log(P2 / P1)


def stagnation_T(T, V):
    """T0 = T + V^2 / (2 cp)."""
    return T + V * V / (2.0 * CP_AIR)


def stagnation_P(P, M):
    """Isentropic stagnation pressure from static pressure and Mach number."""
    return P * (1.0 + 0.5 * (GAMMA - 1.0) * M * M) ** (GAMMA / (GAMMA - 1.0))
