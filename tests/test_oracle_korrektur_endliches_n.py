"""Orakel-Tests (DEMO-PLAYBOOK §12, ORACLE-PLAYBOOK §2): jede Kernroutine gegen einen ANDEREN Rechenweg als die App.

* QSD (dichte symmetrisierte Eigenzerlegung) gegen das Potenzverfahren der gleichmäßigten Kette, gegen den nicht symmetrisierten Eigenlöser `numpy.linalg.eig` und gegen exakte Brüche (N = 2, 3).
* Konvexe Drift (stationär) gegen `fractions` und gegen die Rechnung in Logarithmen mit `numpy.exp/log`.
* Die exakten Momentengleichungen der Herleitung (Generator auf y = x − x*) je Zelle.
* Lebensdauer: 1/λ1 gegen die erwartete Absorptionszeit aus einem linearen Gleichungssystem (`numpy.linalg.solve`) und gegen die Summenformel des Kerns.
* Simulation (vektorisiert, zählerbasiert) gegen eine skalare Python-Schleife mit `kfn_rng.SplitMix64`, bitgleich; Simulationsmittel gegen die QSD innerhalb 4 Standardfehlern.
* Schrittzahlen gegen die Herleitung z²·2Vτ·Λ/g².
Alles klein und schnell (zusammen wenige Sekunden); die großen Raster stehen in test_claims.py."""

import math
from fractions import Fraction

import numpy as np
import pytest

import kfn_evaluation as ev
import kfn_kosten as Ko
import kfn_modelle as M
import kfn_naeherung as Nh
import kfn_qsd as Q
import kfn_sim as S
from kfn_rng import SplitMix64


# ---- Orakel-Rechenwege ----------------------------------------------------------------------------------------------------------------------
def potenzverfahren(n, r0, itmax=400000, tol=1e-15):
    """QSD und λ1 über die gleichmäßigte Kette P = 1 + Q/Λ (Potenzverfahren, bedingt auf Überleben): anderer Rechenweg als jede Eigenzerlegung."""
    i = np.arange(1, n + 1, dtype=np.float64)
    b, d = r0 * i * (n - i) / n, i
    lam = n * (r0 + 1.0) ** 2 / (4.0 * r0)
    nu = np.zeros(n)
    nu[max(0, int(round(n * (1 - 1 / r0))) - 1)] = 1.0
    stay = 1.0 - (b + d) / lam
    s = 1.0
    for _ in range(itmax):
        new = nu * stay
        new[1:] += nu[:-1] * (b[:-1] / lam)
        new[:-1] += nu[1:] * (d[1:] / lam)
        s = new.sum()
        new /= s
        if np.abs(new - nu).sum() < tol:
            nu = new
            break
        nu = new
    return (1.0 - s) * lam, nu


def linkseigen(n, r0):
    """QSD aus dem nicht symmetrisierten Eigenproblem (np.linalg.eig von −Qᵀ), ohne Gewichte π."""
    i = np.arange(1, n + 1, dtype=np.float64)
    b, d = r0 * i * (n - i) / n, i
    a = np.diag(b + d) - np.diag(b[:-1], 1) - np.diag(d[1:], -1)
    w, v = np.linalg.eig(a.T)
    k = int(np.argmin(w.real))
    nu = np.abs(v[:, k].real)
    return float(w[k].real), nu / nu.sum()


def absorptionszeit(n, r0):
    """Erwartete Zeit bis zur Absorption aus jedem Zustand: −Q t = 1 (lineares Gleichungssystem)."""
    i = np.arange(1, n + 1, dtype=np.float64)
    b, d = r0 * i * (n - i) / n, i
    a = np.diag(b + d) - np.diag(b[:-1], 1) - np.diag(d[1:], -1)
    return np.linalg.solve(a, np.ones(n))


def stationaer_log(b, d):
    """Stationäre Verteilung mit numpy.log/exp (anderer Weg als die Kern-Funktion, die dieselbe Produktform nutzt, hier unabhängig geschrieben)."""
    lp = np.concatenate(([0.0], np.cumsum(np.log(b[:-1]) - np.log(d[1:]))))
    p = np.exp(lp - lp.max())
    return p / p.sum()


# ---- QSD ------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,r0", [(2, 2.0), (2, 3.0), (3, 2.0), (3, 3.0), (5, 5.0), (10, 1.5), (20, 1.5), (20, 2.0), (40, 3.0), (60, 1.2)])
def test_qsd_gegen_potenzverfahren_und_nicht_symmetrischen_eigenloeser(n, r0):
    i, nu, lam = M.verteilung(M.sis(r0), n)
    lam_p, nu_p = potenzverfahren(n, r0)
    lam_e, nu_e = linkseigen(n, r0)
    assert np.abs(nu - nu_p).max() < 1e-9
    assert np.abs(nu - nu_e).max() < 1e-9
    assert lam == pytest.approx(lam_p, rel=1e-6, abs=1e-9)
    assert lam == pytest.approx(lam_e, rel=1e-8, abs=1e-12)


def test_n3_r0_2_in_bruechen_das_charakteristische_polynom():
    """−Q für N = 3, R0 = 2 von Hand in Brüchen: Spur 26/3, Summe der 2x2-Hauptminoren 163/9, Determinante 6; λ1 ist die kleinste Nullstelle."""
    a = [[Fraction(7, 3), Fraction(-4, 3), Fraction(0)], [Fraction(-2), Fraction(10, 3), Fraction(-4, 3)], [Fraction(0), Fraction(-3), Fraction(3)]]
    spur = a[0][0] + a[1][1] + a[2][2]
    m = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) + (a[0][0] * a[2][2] - a[0][2] * a[2][0]) + (a[1][1] * a[2][2] - a[1][2] * a[2][1])
    det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    assert (spur, m, det) == (Fraction(26, 3), Fraction(163, 9), Fraction(6))
    lo, hi = 0.0, 1.0
    pol = lambda x: x**3 - float(spur) * x**2 + float(m) * x - float(det)   # noqa: E731
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if pol(lo) * pol(mid) <= 0 else (mid, hi)
    _i, _nu, lam = M.verteilung(M.sis(2.0), 3)
    assert lam == pytest.approx((lo + hi) / 2, abs=1e-12)


def test_n2_in_geschlossener_form():
    """N = 2, R0 = 2: λ² − 4λ + 2 = 0, ν₂/ν₁ = 1/√2, E[x] = √2/2 (Handrechnung im 📐-Expander)."""
    _i, nu, lam = M.verteilung(M.sis(2.0), 2)
    assert lam == pytest.approx(2 - math.sqrt(2), abs=1e-14)
    assert nu[1] / nu[0] == pytest.approx(1 / math.sqrt(2), abs=1e-13)
    assert M.mittelwert(M.sis(2.0), 2) == pytest.approx(math.sqrt(2) / 2, abs=1e-14)


# ---- Konvexe Drift --------------------------------------------------------------------------------------------------------------------------
def konvex_bruch(n, kappa):
    kappa = Fraction(kappa)
    p = [Fraction(1)]
    for i in range(1, n + 1):
        p.append(p[-1] * (kappa * Fraction((n - (i - 1)) ** 2, n)) / i)
    return sum(p[i] * Fraction(i, n) for i in range(n + 1)) / sum(p)


@pytest.mark.parametrize("kappa", [1, 3])
@pytest.mark.parametrize("n", [2, 3, 10, 40, 160])
def test_konvexe_drift_gegen_exakte_brueche(kappa, n):
    assert M.mittelwert(M.konvex(float(kappa)), n) == pytest.approx(float(konvex_bruch(n, kappa)), abs=1e-13)


def test_stationaere_verteilung_gegen_logarithmen_weg():
    for n in (2, 5, 40, 300):
        i, b, d = M.raten(M.konvex(3.0), n)
        assert np.abs(Q.stationary(b, d) - stationaer_log(b, d)).max() < 1e-12


# ---- Momentengleichungen ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("r0", [1.5, 2.0, 3.0])
@pytest.mark.parametrize("n", [20, 40, 80, 160])
def test_exakte_momentengleichungen(r0, n):
    """E[Lg] = −λ1·E[g] für g = x, y², y³ (y = x − x*), mit dem Randterm des Sprungs nach 0; gilt für jedes N auf 1e-12."""
    i, nu, lam = M.verteilung(M.sis(r0), n)
    x = i / n
    xs = 1 - 1 / r0
    y = x - xs
    f = r0 * x * (1 - x) - x
    g = r0 * x * (1 - x) + x
    assert float(nu @ f) == pytest.approx(-lam * float(nu @ x), abs=1e-12)
    assert float(nu @ (2 * y * f + g / n)) - nu[0] * xs**2 == pytest.approx(-lam * float(nu @ y**2), abs=1e-12)
    assert float(nu @ (3 * y**2 * f + 3 * y * g / n + f / n**2)) + nu[0] * xs**3 == pytest.approx(-lam * float(nu @ y**3), abs=1e-12)


def test_ohne_randterm_stimmt_die_gleichung_bei_kleinem_n_nicht():
    """Gegenprobe, dass die Prüfung oben nicht leer ist: ohne den Randterm weicht die Gleichung für y² bei N = 20, R0 = 1,5 um mehr als 1e-3 ab."""
    i, nu, lam = M.verteilung(M.sis(1.5), 20)
    x = i / 20
    xs = 1 - 1 / 1.5
    y = x - xs
    f = 1.5 * x * (1 - x) - x
    g = 1.5 * x * (1 - x) + x
    assert abs(float(nu @ (2 * y * f + g / 20)) + lam * float(nu @ y**2)) > 1e-3


# ---- Lebensdauer ----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,r0", [(4, 2.0), (10, 2.0), (15, 1.5), (20, 2.0), (30, 3.0), (20, 5.0)])
def test_lebensdauer_gegen_lineares_gleichungssystem_und_summen(n, r0):
    i, b, d = M.raten(M.sis(r0), n)
    lam, nu = Q.qsd(b, d)
    t = float(nu @ absorptionszeit(n, r0))
    assert t == pytest.approx(1.0 / lam, rel=1e-6)
    assert Q.lifetime_from_sums(b, d, nu) == pytest.approx(t, rel=1e-6)


def test_stationaerer_mittelwert_bei_winzigem_lambda():
    """Bei λ1 < 1e-12 ist die QSD die stationäre Verteilung der reflektierten Kette (zweiter Weg zu E[x], ohne Eigenproblem)."""
    for n, r0 in ((240, 2.0), (320, 2.0), (160, 3.0), (80, 5.0)):
        i, b, d = M.raten(M.sis(r0), n)
        lam, nu = Q.qsd(b, d)
        assert lam < 1e-12
        assert abs(float(stationaer_log(b, d) @ (i / n)) - float(nu @ (i / n))) < 1e-10


# ---- Simulation -----------------------------------------------------------------------------------------------------------------------------
def skalare_simulation(n, r0, laeufe, schritte, seed):
    """Dieselbe gleichmäßigte Kette mit einer Python-Schleife und kfn_rng.SplitMix64 (Zähler t·R + r + 1 = Position im Strom)."""
    g = SplitMix64(seed)
    strom = [g.random() for _ in range(laeufe * schritte)]
    lam = n * (r0 + 1.0) ** 2 / (4.0 * r0)
    einschwing, abstand = int(lam * 10.0), max(1, int(round(lam * 0.5)))
    tb = [r0 * i * (n - i) / n / lam for i in range(n + 1)]
    tc = [(r0 * i * (n - i) / n + i) / lam for i in range(n + 1)]
    mittel_lauf, lebend = [], 0
    for r in range(laeufe):
        i = int(round(n * (1.0 - 1.0 / r0)))
        s, k = 0.0, 0
        for t in range(schritte):
            u = strom[t * laeufe + r]
            i += 2 * (u < tb[i]) - (u < tc[i])
            if t + 1 > einschwing and (t + 1 - einschwing) % abstand == 0 and i > 0:
                s += i / n
                k += 1
        lebend += i > 0
        if k:
            mittel_lauf.append(s / k)
    return float(np.mean(mittel_lauf)), float(np.std(mittel_lauf, ddof=1) / math.sqrt(len(mittel_lauf))), lebend


@pytest.mark.parametrize("n,r0,laeufe,schritte,seed", [(20, 2.0, 5, 1200, 7), (40, 3.0, 4, 1500, 12345), (12, 2.0, 6, 900, 99)])
def test_vektorisierte_simulation_ist_bitgleich_zur_skalaren(n, r0, laeufe, schritte, seed):
    sim = S.simuliere(n, r0, laeufe, schritte, seed)
    mittel, se, lebend = skalare_simulation(n, r0, laeufe, schritte, seed)
    assert sim.mittel == pytest.approx(mittel, rel=1e-13, abs=1e-15)
    assert sim.se == pytest.approx(se, rel=1e-10, abs=1e-15)
    assert sim.lebend == lebend


@pytest.mark.parametrize("n,r0,seed", [(80, 2.0, 11), (80, 3.0, 12), (160, 3.0, 13)])
def test_simulationsmittel_trifft_die_qsd_innerhalb_vier_standardfehlern(n, r0, seed):
    sim = S.simuliere(n, r0, 64, 30000, seed)
    exakt = M.mittelwert(M.sis(r0), n)
    assert sim.lebend == 64 and sim.auswertbar == 64
    assert abs(sim.mittel - exakt) < 4 * sim.se


# ---- Kosten ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("r0,n", [(2.0, 80), (3.0, 160), (2.0, 40)])
def test_schrittzahl_gegen_die_herleitung(r0, n):
    """Lauf-Schritte = z²·2Vτ·Λ/g² mit V = 1/(R0 N), τ = 1/(R0 − 1), Λ = N(R0+1)²/(4R0), g = Lücke; die geschlossenen Formeln folgen daraus."""
    lam = n * (r0 + 1) ** 2 / (4 * r0)
    v, tau = 1 / (r0 * n), 1 / (r0 - 1)
    g0 = 1 / ((r0 - 1) * n)
    g1 = r0 * (r0 + 1) / (r0 - 1) ** 3 / n**2
    assert Ko.schritte_formel(r0, n, 0) == pytest.approx(9 * 2 * v * tau * lam / g0**2, rel=1e-12)
    assert Ko.schritte_formel(r0, n, 1) == pytest.approx(9 * 2 * v * tau * lam / g1**2, rel=1e-12)
    assert Ko.schritte_aus_luecke(r0, n, g0) == pytest.approx(Ko.schritte_formel(r0, n, 0), rel=1e-12)


def test_naeherung_k_anteil_gegen_direkte_rechnung():
    z = ev.zelle(20, 1.5)
    xs, a1, a2 = Nh.naeherungen(1.5, 20)
    assert z.k1 == pytest.approx(1 - abs(z.mittel - a1) / abs(z.mittel - xs), abs=1e-15)
    assert z.k2 == pytest.approx(1 - abs(z.mittel - a2) / abs(z.mittel - xs), abs=1e-15)
