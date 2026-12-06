"""Engineering performance score.

The score is built ONLY from engineering criteria computed by the physics
engine (no arbitrary game points):

| Component              | Pts | Full marks when ...                                   |
|------------------------|-----|-------------------------------------------------------|
| Energy ratio (ER)      | 35  | ER >= 3.0 (jet power / fan fluid power); 0 at ER <= 1  |
| Diffuser efficiency    | 25  | Cp/Cp_ideal >= 1.0; 0 at <= 0.6                        |
| Flow quality           | 15  | 6 <= CR <= 12 and no diffuser separation               |
| Operating limits       | 15  | no warnings (-15 per danger, -5 per caution)           |
| Conservation accuracy  | 10  | mass & energy residuals < 1e-6 (log scale to 1e-2)     |
"""
import math
from dataclasses import dataclass, field


def _ramp(x, lo, hi):
    """0 at x<=lo, 1 at x>=hi, linear in between."""
    if hi == lo:
        return 1.0 if x >= hi else 0.0
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


@dataclass
class ScoreCard:
    total: float
    grade: str
    parts: list = field(default_factory=list)   # (name, points, max, note)


def grade_of(total):
    for cut, g in ((90, "A"), (80, "B"), (70, "C"), (60, "D")):
        if total >= cut:
            return g
    return "F"


def engineering_score(geom, perf, residuals):
    parts = []
    if perf.mdot <= 0:
        return ScoreCard(0.0, "-", [("Fan stopped", 0, 100, "Start the fan to be scored.")])

    er = perf.energy_ratio
    parts.append(("Energy ratio", 35 * _ramp(er, 1.0, 3.0), 35,
                  f"ER = {er:.2f} (jet power / fan fluid power)"))

    eta = perf.diffuser_eff
    parts.append(("Diffuser efficiency", 25 * _ramp(eta, 0.6, 1.0), 25,
                  f"Cp/Cp_ideal = {eta:.2f}"))

    cr = geom.contraction_ratio
    fq = 1.0
    if cr < 6:
        fq *= _ramp(cr, 1.0, 6.0)
    elif cr > 12:
        fq *= max(0.0, 1 - (cr - 12) / 8)
    if geom.diffuser_equiv_cone_half_angle_deg > 5:
        fq *= 0.3
    parts.append(("Flow quality", 15 * fq, 15,
                  f"CR = {cr:.1f}, diffuser angle {geom.diffuser_equiv_cone_half_angle_deg:.1f} deg"))

    n_d = sum(w.level == "danger" for w in perf.warnings)
    n_c = sum(w.level == "caution" for w in perf.warnings)
    parts.append(("Operating limits", max(0.0, 15 - 15 * n_d - 5 * n_c), 15,
                  f"{n_d} danger, {n_c} caution warnings"))

    worst = max(residuals["mass"], residuals["energy"], 1e-16)
    acc = _ramp(-math.log10(worst), 2.0, 6.0)
    parts.append(("Conservation accuracy", 10 * acc, 10,
                  f"worst residual {worst:.1e}"))

    total = sum(p[1] for p in parts)
    return ScoreCard(total, grade_of(total), parts)
