"""Die Näherungen: Gleichung (a0 = x*), 1. Ordnung (a1 = x* + c/N) und 2. Ordnung (a2 = a1 + d/N²), und der gelöste Anteil k.

SIS: c = −1/(R0−1), d = −R0(R0+1)/(R0−1)³, N* = d/c = R0(R0+1)/(R0−1)². Herleitung aus den exakten Momentengleichungen (README, 📐-Expander).
Allgemein in einer Dimension: c = F″(x*)·G(x*)/(4·F′(x*)²), Leitordnung für N → ∞ (Voraussetzung: eine Dimension, Raten N·b(x) und N·d(x) genau, stabiler
Fixpunkt); bei kleinem N gilt sie nicht.
"""

import math

import kfn_constants as C
import kfn_modelle as M


def c_koeff(r0: float) -> float:
    """c des SIS: E[x] ≈ x* + c/N."""
    return -1.0 / (r0 - 1.0)


def d_koeff(r0: float) -> float:
    """d des SIS: der Term 1/N² der 2. Ordnung."""
    return -r0 * (r0 + 1.0) / (r0 - 1.0) ** 3


def n_stern(r0: float) -> float:
    """N* = d/c: ab etwa dieser Größe überwiegt der Term 1/N den Term 1/N²."""
    return r0 * (r0 + 1.0) / (r0 - 1.0) ** 2


def c_allgemein(modell: M.Modell) -> float:
    """c = F″(x*)·G(x*)/(4·F′(x*)²) für ein beliebiges der drei Modelle."""
    f1, f2, g = M.ableitungen(modell)
    return f2 * g / (4.0 * f1**2)


def naeherungen(r0: float, n: int) -> tuple[float, float, float]:
    """(a0, a1, a2) des SIS bei der Größe N."""
    xs = 1.0 - 1.0 / r0
    a1 = xs + c_koeff(r0) / n
    return xs, a1, a1 + d_koeff(r0) / n**2


def k_anteil(mittel: float, xs: float, a: float) -> float:
    """Gelöster Anteil der Lücke: k = 1 − |E − a|/|E − x*|. k < 0: die Näherung ist schlechter als die Gleichung; k nahe 1: fast die ganze Lücke gelöst.
    Bei E = x* (Nenner 0) ist k nicht definiert (nan)."""
    luecke = abs(mittel - xs)
    if luecke == 0.0:
        return math.nan
    return 1.0 - abs(mittel - a) / luecke


def k_lesbar(mittel: float, xs: float, a1: float) -> bool:
    """k ist nur lesbar, wenn die Lücke der Gleichung nicht winzig gegen die Verschiebung c/N ist (Konvention dieser Demo: mindestens NENNER_LESBAR davon);
    nahe einem Vorzeichenwechsel von E − x* geht der Nenner gegen 0 und k explodiert."""
    return abs(mittel - xs) >= C.NENNER_LESBAR * abs(a1 - xs) and abs(mittel - xs) > 0.0
