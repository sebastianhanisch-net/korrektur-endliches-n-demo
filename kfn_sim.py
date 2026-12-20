"""Simulation des SIS mit der gleichmäßigten Kette (Uniformisierung): dient nur als Kostenzeuge (Experiment 4), nicht als Wahrheit.

* **Gleichmäßigte Kette:** Gesamtrate Λ = N·(R0+1)²/(4·R0) (größte Summe b+d über alle Zustände); je Schritt und Lauf **ein** SplitMix64-Wert u:
  u < b_I/Λ → Befall (I+1), b_I/Λ ≤ u < (b_I+d_I)/Λ → Genesung (I−1), sonst nichts. Die Zeit ist die Schrittzahl geteilt durch Λ; keine Logarithmen.
* **Zufallsquelle:** zählerbasiertes, vektorisiertes SplitMix64; der k-te Wert zum Zufalls-Seed s ist bitgleich der k-ten Ausgabe von `kfn_rng.SplitMix64(s).random()`
  (tests/test_sim.py). Der Zähler des Schritts t im Lauf r ist t·R + r + 1.
* **Messung:** nach `einschwing` Schritten alle `abstand` Schritte der Anteil I/N, solange der Lauf nicht ausgestorben ist (bedingt auf Überleben).
* **Zähleinheit:** Lauf-Schritt = ein Schritt eines Laufs; angegeben wird immer die Summe über alle Läufe.
"""

from dataclasses import dataclass

import numpy as np

import kfn_constants as C

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def mix64(z) -> np.ndarray:
    """SplitMix64-Mischfunktion auf einem uint64-Array (Überläufe sind gewollt)."""
    z = np.asarray(z, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        return z ^ (z >> np.uint64(31))


def uniform(seed: int, counter) -> np.ndarray:
    """Gleichverteilt in [0, 1) mit 53 Bit; `counter` ist ein ganzzahliges Array ab 1. Der k-te Wert ist die k-te Ausgabe von SplitMix64(seed)."""
    c = np.asarray(counter, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(seed & ((1 << 64) - 1)) + c * _GOLDEN
    return (mix64(z) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def lambda_gesamt(n: int, r0: float) -> float:
    """Gesamtrate Λ der gleichmäßigten Kette: größte Summe b_I + d_I über alle Zustände."""
    return n * (r0 + 1.0) ** 2 / (4.0 * r0)


def mess_plan(n: int, r0: float) -> tuple[int, int]:
    """(Einschwingzeit in Schritten, Messabstand in Schritten): 10 Zeiteinheiten Einschwingen, danach alle 0,5 Zeiteinheiten."""
    lam = lambda_gesamt(n, r0)
    return int(lam * C.EINSCHWING_ZEIT), max(1, int(round(lam * C.MESS_ABSTAND_ZEIT)))


def start_zustand(n: int, r0: float) -> int:
    """Startzustand I0 = round(N·x*) (Banker-Rundung; N·x* = 40 bei R0 = 2, N = 80)."""
    return int(round(n * (1.0 - 1.0 / r0)))


@dataclass(frozen=True)
class SimErgebnis:
    n: int
    r0: float
    laeufe: int
    schritte_je_lauf: int
    lauf_schritte: int        # Summe über alle Läufe
    mittel: float             # Mittel der Laufmittel (nur Läufe mit mindestens einer Messung)
    se: float                 # Standardfehler dieses Mittels (nan bei weniger als 2 auswertbaren Läufen)
    auswertbar: int           # Läufe mit mindestens einer Messung
    lebend: int               # Läufe, die am Ende noch nicht ausgestorben sind
    messungen_je_lauf: float  # mittlere Zahl der Messungen je auswertbarem Lauf


def simuliere(n: int, r0: float, laeufe: int, schritte: int, seed: int, block: int = 2048) -> SimErgebnis:
    """R Läufe der gleichmäßigten Kette ab I0 = round(N·x*), je `schritte` Schritte. Rein und deterministisch in (n, r0, laeufe, schritte, seed)."""
    lam = lambda_gesamt(n, r0)
    einschwing, abstand = mess_plan(n, r0)
    i_alle = np.arange(0, n + 1, dtype=np.float64)
    b = r0 * i_alle * (n - i_alle) / n
    tb, tc = b / lam, (b + i_alle) / lam
    zustand = np.full(laeufe, start_zustand(n, r0), dtype=np.int64)
    ids = np.arange(laeufe, dtype=np.int64)
    summe = np.zeros(laeufe)
    zahl = np.zeros(laeufe, dtype=np.int64)
    t = 0
    while t < schritte:
        nb = min(block, schritte - t)
        zaehler = (t + np.arange(nb, dtype=np.int64))[:, None] * laeufe + ids[None, :] + 1
        u = uniform(seed, zaehler)
        for k in range(nb):
            uk = u[k]
            zustand = zustand + 2 * (uk < tb[zustand]) - (uk < tc[zustand])
            schritt = t + k + 1
            if schritt > einschwing and (schritt - einschwing) % abstand == 0:
                summe += zustand / float(n)
                zahl += zustand > 0
        t += nb
    ok = zahl > 0
    anzahl = int(ok.sum())
    mittel_lauf = summe[ok] / zahl[ok]
    mittel = float(mittel_lauf.mean()) if anzahl else float("nan")
    se = float(mittel_lauf.std(ddof=1) / np.sqrt(anzahl)) if anzahl > 1 else float("nan")
    return SimErgebnis(n, r0, laeufe, schritte, laeufe * schritte, mittel, se, anzahl, int((zustand > 0).sum()), float(zahl[ok].mean()) if anzahl else 0.0)
