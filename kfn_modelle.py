"""Die drei Modelle der Demo: SIS (Betriebe im Verbund) und zwei Kontrollmodelle mit anderer Krümmung der Drift (kein „Befall“, nur Mathematik).

Alle drei sind eindimensionale Geburts-Todes-Ketten mit Raten N·b(x) und N·d(x) (x = I/N). Die Gleichung für den Mittelwert ist dx/dt = F(x) = b(x) − d(x).
* **SIS:** b = R0·x(1−x), d = x, F = R0·x(1−x) − x; Absorption bei I = 0; Wahrheit = QSD auf I = 1..N.
* **Konvex** (κ): b = κ(1−x)², d = x, F = κ(1−x)² − x; keine Absorption (auch I = 0 darf wieder Geburten haben); Wahrheit = stationäre Verteilung auf I = 0..N.
* **Kubisch** (κ): b = κ·x(1−x)², d = x, F = κ·x(1−x)² − x; Absorption bei I = 0; Wahrheit = QSD auf I = 1..N.

Für alle drei gilt G(x*) = b(x*) + d(x*) = 2x*, F′(x*), F″(x*) stehen in geschlossener Form unten (nachgerechnet in tests/test_naeherung.py).
"""

import math
from dataclasses import dataclass

import numpy as np

import kfn_qsd as Q


@dataclass(frozen=True)
class Modell:
    art: str       # "sis", "konvex" oder "kubisch"
    parameter: float   # R0 (SIS) bzw. κ

    @property
    def absorbierend(self) -> bool:
        return self.art != "konvex"


def sis(r0: float) -> Modell:
    return Modell("sis", float(r0))


def konvex(kappa: float) -> Modell:
    return Modell("konvex", float(kappa))


def kubisch(kappa: float) -> Modell:
    return Modell("kubisch", float(kappa))


def drift(m: Modell, x: float) -> float:
    """F(x) = b(x) − d(x), die Gleichung für den Mittelwert: dx/dt = F(x)."""
    p = m.parameter
    if m.art == "sis":
        return p * x * (1 - x) - x
    if m.art == "konvex":
        return p * (1 - x) ** 2 - x
    return p * x * (1 - x) ** 2 - x


def fixpunkt(m: Modell) -> float:
    """Der stabile Fixpunkt x* > 0 von F."""
    p = m.parameter
    if m.art == "sis":
        return 1.0 - 1.0 / p
    if m.art == "konvex":
        return ((2 * p + 1) - math.sqrt(4 * p + 1)) / (2 * p)   # κx² − (2κ+1)x + κ = 0, kleinere Wurzel
    return 1.0 - 1.0 / math.sqrt(p)                              # κ(1−x)² = 1


def ableitungen(m: Modell) -> tuple[float, float, float]:
    """(F′(x*), F″(x*), G(x*)) in geschlossener Form; G = b + d am Fixpunkt (die Streuung je Schritt, in Einheiten von 1/N)."""
    p = m.parameter
    xs = fixpunkt(m)
    if m.art == "sis":
        return 1.0 - p, -2.0 * p, 2.0 * xs
    if m.art == "konvex":
        return -2.0 * p * (1 - xs) - 1.0, 2.0 * p, p * (1 - xs) ** 2 + xs
    return p * (1 - xs) * (1 - 3 * xs) - 1.0, p * (6 * xs - 4.0), p * xs * (1 - xs) ** 2 + xs


def raten(m: Modell, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Zustände I, Geburtsraten b_I, Todesraten d_I). Absorbierende Modelle: I = 1..N; konvex: I = 0..N."""
    if m.art == "sis":
        b, d = Q.sis_rates(n, m.parameter)
        return np.arange(1, n + 1, dtype=np.float64), b, d
    if m.art == "kubisch":
        i = np.arange(1, n + 1, dtype=np.float64)
        return i, m.parameter * i * (n - i) ** 2 / n**2, i.copy()
    i = np.arange(0, n + 1, dtype=np.float64)
    return i, m.parameter * (n - i) ** 2 / n, i.copy()


def verteilung(m: Modell, n: int) -> tuple[np.ndarray, np.ndarray, float | None]:
    """(Zustände I, Wahrscheinlichkeiten, λ1). Absorbierend: QSD und ihr λ1; konvex: stationäre Verteilung, λ1 gibt es nicht (None)."""
    i, b, d = raten(m, n)
    if m.absorbierend:
        lam, nu = Q.qsd(b, d)
        return i, nu, lam
    return i, Q.stationary(b, d), None


def mittelwert(m: Modell, n: int) -> float:
    """Mittelwert des Anteils x = I/N unter der Wahrheit des Modells (QSD bzw. stationäre Verteilung)."""
    i, p, _lam = verteilung(m, n)
    return Q.mittel_anteil(p, i, n)
