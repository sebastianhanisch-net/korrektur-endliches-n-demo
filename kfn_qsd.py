"""Quasistationäre Verteilung (QSD) einer Geburts-Todes-Kette mit Absorption bei 0, und stationäre Verteilung ohne Absorption.

Die QSD ist die Verteilung der Zustände 1..N, **bedingt darauf, dass die Epidemie noch läuft**: der linke Eigenvektor der Generatormatrix der Zustände 1..N
zum kleinsten Eigenwert λ1 (λ1 = Rate, mit der die QSD ausstirbt). Weg: die Matrix wird mit den Gewichten π der reflektierten Kette symmetrisiert
(Detailgleichgewicht), die symmetrische tridiagonale Matrix dicht mit `numpy.linalg.eigh` zerlegt.

Jede Regel ist eine eigene Funktion mit expliziten Ein- und Ausgaben (DEMO-PLAYBOOK §1b). Kein Zufall, kein Modul-Zustand.

λ1 wird nur ab `kfn_constants.LAMBDA_LESBAR` (10⁻⁸, Konvention) angezeigt; der absolute Fehler der Zerlegung liegt bei etwa 3·10⁻¹⁴, für λ1 unter etwa 10⁻¹³ kann es negativ ausfallen.
"""

import numpy as np


def sis_rates(n: int, r0: float) -> tuple[np.ndarray, np.ndarray]:
    """Geburts- und Todesraten des SIS auf den Zuständen I = 1..N: b_I = R0·I·(N−I)/N (Befall), d_I = I (Genesung, Rate 1)."""
    i = np.arange(1, n + 1, dtype=np.float64)
    return r0 * i * (n - i) / n, i.copy()


def log_weights(b: np.ndarray, d: np.ndarray) -> np.ndarray:
    """log π_k mit π_{k+1}/π_k = b_k/d_{k+1}, π_0 = 1 (Detailgleichgewicht der Kette ohne Absorption). b hat die Länge m, d ebenfalls (d[0] wird nicht gebraucht)."""
    if len(b) == 1:
        return np.zeros(1)
    return np.concatenate(([0.0], np.cumsum(np.log(b[:-1] / d[1:]))))


def stationary(b: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Stationäre Verteilung der reflektierten Kette (Produktform, kein Eigenproblem). Zustände in der Reihenfolge von b und d."""
    logpi = log_weights(b, d)
    p = np.exp(logpi - logpi.max())
    return p / p.sum()


def qsd(b: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray]:
    """(λ1, ν): kleinster Eigenwert und quasistationäre Verteilung der Zustände (b, d gelten für die Zustände 1..m, Absorption unterhalb des ersten Zustands).

    −Q der transienten Zustände ist tridiagonal mit Diagonale b+d, Nebendiagonalen −b (oben) und −d (unten). Symmetrisiert wird mit √(b_k d_{k+1}); der
    Eigenvektor der symmetrischen Matrix mal √π ist der linke Eigenvektor von −Q, also die QSD (Vorzeichen so, dass alle Einträge ≥ 0 sind).
    """
    off = np.sqrt(b[:-1] * d[1:])
    a = np.diag(b + d) - np.diag(off, 1) - np.diag(off, -1)
    w, v = np.linalg.eigh(a)
    logpi = log_weights(b, d)
    nu = np.abs(np.exp(0.5 * (logpi - logpi.max())) * v[:, 0])
    return float(w[0]), nu / nu.sum()


def mittel_anteil(p: np.ndarray, zustaende: np.ndarray, n: int) -> float:
    """Erwartungswert des Anteils x = I/N unter der Verteilung p auf den Zuständen I."""
    return float(p @ (zustaende / n))


def lifetime_from_sums(b: np.ndarray, d: np.ndarray, nu: np.ndarray) -> float:
    """Erwartete Lebensdauer ab der QSD, ohne Eigenwert: Summe positiver Terme (Zeit k → k−1 ist r_k/d_k mit r_m = 1, r_i = 1 + (b_i/d_{i+1}) r_{i+1}).
    Läuft bei sehr langen Lebensdauern über (dann inf); Zustände 1..m wie in `qsd`."""
    m = len(b)
    r = np.empty(m)
    r[-1] = 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(m - 2, -1, -1):
            r[i] = 1.0 + (b[i] / d[i + 1]) * r[i + 1]
        return float(nu @ np.cumsum(r / d))
