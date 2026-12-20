"""Kosten der Beobachtung: wie viele Lauf-Schritte insgesamt braucht eine Simulation, um eine Lücke mit z Standardfehlern zu sehen?

Herleitung (Führungsordnung): Nahe x* ist x = I/N ein Ornstein-Uhlenbeck-Prozess mit Rückkehrrate R0−1 (Zeitkonstante τ = 1/(R0−1)) und Varianz V = 1/(R0·N).
Das Zeitmittel über die Gesamtzeit T hat die Varianz 2Vτ/T. Die gleichmäßigte Kette macht Λ Schritte je Zeiteinheit, also T = (Lauf-Schritte insgesamt)/Λ.
Eine Lücke g wird mit z Standardfehlern gesehen, wenn z²·2Vτ/T ≤ g², also bei  Lauf-Schritte = z²·2Vτ·Λ/g².

Die Varianz ist die Führungsordnung: bei kleinem N weicht die exakte asymptotische Varianz davon ab; die Zahl ist ein Richtwert.
"""

import kfn_naeherung as Nh
from kfn_sim import lambda_gesamt


def schritte_aus_luecke(r0: float, n: int, luecke: float, z: float = 3.0) -> float:
    """Lauf-Schritte insgesamt (Summe über alle Läufe), damit eine Lücke `luecke` mit z Standardfehlern gesehen wird. Bei Lücke 0 gibt es keine endliche Zahl (inf)."""
    if luecke == 0.0:
        return float("inf")
    v = 1.0 / (r0 * n)
    tau = 1.0 / (r0 - 1.0)
    return z**2 * 2.0 * v * tau * lambda_gesamt(n, r0) / luecke**2


def schritte_formel(r0: float, n: int, ordnung: int, z: float = 3.0) -> float:
    """Geschlossene Formeln der Führungsordnung: Gleichung z²(R0+1)²(R0−1)N²/(2R0²); 1. Ordnung z²(R0−1)⁵N⁴/(2R0⁴) (Lücke d/N² statt der exakten)."""
    if ordnung == 0:
        return z**2 * (r0 + 1.0) ** 2 * (r0 - 1.0) * n**2 / (2.0 * r0**2)
    if ordnung == 1:
        return z**2 * (r0 - 1.0) ** 5 * n**4 / (2.0 * r0**4)
    raise ValueError("ordnung muss 0 oder 1 sein")


def schritte_exakt(r0: float, n: int, mittel: float, ordnung: int, z: float = 3.0) -> float:
    """Lauf-Schritte für z Standardfehler an der Lücke zwischen dem exakten Mittelwert `mittel` und der Näherung der Ordnung 0, 1 oder 2."""
    a0, a1, a2 = Nh.naeherungen(r0, n)
    a = (a0, a1, a2)[ordnung]
    return schritte_aus_luecke(r0, n, mittel - a, z)
