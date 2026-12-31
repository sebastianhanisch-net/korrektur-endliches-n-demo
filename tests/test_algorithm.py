"""Kern gegen Handrechnung (DEMO-PLAYBOOK §1b): die Erwartungswerte stehen als Rechnung im Test, nicht als vom Code abgeschriebene Zahl.

Jede Einheit des Kerns (Raten, QSD, Näherungen, gelöster Anteil, Ableitungen der Modelle, Schrittzahlen) an einer Mini-Instanz, die von Hand gerechnet ist."""

import math

import numpy as np
import pytest

import kfn_kosten as Ko
import kfn_modelle as M
import kfn_naeherung as Nh
import kfn_qsd as Q


def test_sis_raten_von_hand_n3_r0_2():
    """N = 3, R0 = 2: b = 2·I·(3−I)/3 = 4/3, 4/3, 0 und d = 1, 2, 3."""
    b, d = Q.sis_rates(3, 2.0)
    assert list(b) == pytest.approx([4 / 3, 4 / 3, 0.0]) and list(d) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("r0", [2.0, 3.0, 1.5])
def test_n2_geschlossen(r0):
    """N = 2: −Q = [[R0/2 + 1, −R0/2], [−2, 2]], λ² − (R0/2 + 3)λ + 2 = 0, ν₂/ν₁ = (R0/2 + 1 − λ)/2·… aus der ersten Komponente, E[x] = (1/2 + r)/(1 + r)."""
    lam = ((r0 / 2 + 3) - math.sqrt((r0 / 2 + 3) ** 2 - 8)) / 2
    r = r0 / (2 * (2 - lam))
    _i, nu, lam_k = M.verteilung(M.sis(r0), 2)
    assert lam_k == pytest.approx(lam, abs=1e-13)
    assert M.mittelwert(M.sis(r0), 2) == pytest.approx((0.5 + r) / (1 + r), abs=1e-13)


def test_n3_r0_2_mittelwert_ueber_x_stern():
    """E[x] = 0,59824 bei N = 3, R0 = 2 (Kreuzprodukt von Hand), über x* = 0,5."""
    assert M.mittelwert(M.sis(2.0), 3) == pytest.approx(0.59824, abs=5e-6)


def test_n3_r0_3_genau_auf_x_stern():
    """N = 3, R0 = 3: −Q = [[3, −2, 0], [−2, 4, −2], [0, −3, 3]]; ν = (1, (3 − λ)/2, 1) ⇒ E[I] = 2 ⇒ E[x] = 2/3 = x* (Symmetrie ν₃ = ν₁)."""
    lam = (7 - math.sqrt(41)) / 2
    i, nu, lam_k = M.verteilung(M.sis(3.0), 3)
    assert lam_k == pytest.approx(lam, abs=1e-13)
    assert nu[0] == pytest.approx(nu[2], abs=1e-13)
    assert M.mittelwert(M.sis(3.0), 3) == pytest.approx(2 / 3, abs=1e-14)


@pytest.mark.parametrize("r0,c,d", [(2.0, -1.0, -6.0), (1.5, -2.0, -30.0), (3.0, -0.5, -1.5)])
def test_koeffizienten_von_hand(r0, c, d):
    """c = −1/(R0−1), d = −R0(R0+1)/(R0−1)³: R0 = 2: −1 und −2·3/1; R0 = 1,5: −2 und −1,5·2,5/0,125; R0 = 3: −1/2 und −3·4/8."""
    assert Nh.c_koeff(r0) == pytest.approx(c, abs=1e-14) and Nh.d_koeff(r0) == pytest.approx(d, abs=1e-12)
    assert Nh.n_stern(r0) == pytest.approx(d / c, rel=1e-12)


def test_naeherungen_von_hand_r0_2_n_20():
    xs, a1, a2 = Nh.naeherungen(2.0, 20)
    assert (xs, a1) == (0.5, 0.5 - 1 / 20) and a2 == pytest.approx(0.5 - 1 / 20 - 6 / 400)


def test_k_anteil_von_hand():
    """E = 0,45, x* = 0,5, a = 0,48: k = 1 − 0,03/0,05 = 0,4; a auf der anderen Seite (0,40): k = 1 − 0,05/0,05 = 0; a = 0,35: k = −1."""
    assert Nh.k_anteil(0.45, 0.5, 0.48) == pytest.approx(0.4)
    assert Nh.k_anteil(0.45, 0.5, 0.40) == pytest.approx(0.0, abs=1e-12)
    assert Nh.k_anteil(0.45, 0.5, 0.35) == pytest.approx(-1.0)
    assert math.isnan(Nh.k_anteil(0.5, 0.5, 0.4))   # Nenner 0: nicht definiert


def test_lesbarkeit_von_k():
    assert Nh.k_lesbar(0.45, 0.5, 0.40)            # Lücke 0,05 gegen Verschiebung 0,1
    assert not Nh.k_lesbar(0.499, 0.5, 0.40)       # Lücke 0,001 < ein Zehntel von 0,1
    assert not Nh.k_lesbar(0.5, 0.5, 0.40)


def test_modelle_fixpunkt_und_ableitungen_von_hand():
    """Kubisch κ = 4: x* = 1/2, F′ = 4·(1/2)(1−3/2) − 1 = −2, F″ = 4·(3 − 4) = −4, G = 1, c = −4·1/(4·4) = −1/4. SIS R0 = 2: x* = 1/2, F′ = −1, F″ = −4, G = 1."""
    m = M.kubisch(4.0)
    assert M.fixpunkt(m) == pytest.approx(0.5)
    assert M.ableitungen(m) == pytest.approx((-2.0, -4.0, 1.0))
    assert Nh.c_allgemein(m) == pytest.approx(-0.25)
    s = M.sis(2.0)
    assert M.ableitungen(s) == pytest.approx((-1.0, -4.0, 1.0)) and Nh.c_allgemein(s) == pytest.approx(-1.0)
    k = M.konvex(1.0)
    assert M.fixpunkt(k) == pytest.approx((3 - math.sqrt(5)) / 2) and abs(M.drift(k, M.fixpunkt(k))) < 1e-15
    assert Nh.c_allgemein(k) == pytest.approx(0.07639, abs=1e-5)
    assert Nh.c_allgemein(M.konvex(3.0)) == pytest.approx(0.13056, abs=1e-5)


def test_ableitungen_gegen_finite_differenzen():
    """F′ und F″ in geschlossener Form gegen zentrale Differenzen der Drift (anderer Weg)."""
    h = 1e-4
    for m in (M.sis(1.5), M.sis(7.0), M.konvex(1.0), M.konvex(3.0), M.kubisch(4.0), M.kubisch(9.0)):
        xs = M.fixpunkt(m)
        f1 = (M.drift(m, xs + h) - M.drift(m, xs - h)) / (2 * h)
        f2 = (M.drift(m, xs + h) - 2 * M.drift(m, xs) + M.drift(m, xs - h)) / h**2
        a1, a2, g = M.ableitungen(m)
        assert a1 == pytest.approx(f1, abs=1e-6) and a2 == pytest.approx(f2, abs=1e-4)
        assert g == pytest.approx(2 * xs, abs=1e-12)    # G = b + d = 2x* an jedem Fixpunkt (b = d)


def test_schrittzahlen_von_hand():
    """z = 3, R0 = 2, N = 80: Gleichung 9·9·1·6400/(2·4) = 64 800; 1. Ordnung 9·1·80⁴/(2·16) = 11 520 000."""
    assert Ko.schritte_formel(2.0, 80, 0) == pytest.approx(64800.0)
    assert Ko.schritte_formel(2.0, 80, 1) == pytest.approx(11520000.0, rel=1e-12)
    assert Ko.schritte_formel(2.0, 160, 0) / Ko.schritte_formel(2.0, 80, 0) == pytest.approx(4.0)
    assert Ko.schritte_formel(2.0, 160, 1) / Ko.schritte_formel(2.0, 80, 1) == pytest.approx(16.0)


def test_raten_der_modelle_haben_die_richtige_laenge_und_form():
    i, b, d = M.raten(M.sis(2.0), 5)
    assert list(i) == [1, 2, 3, 4, 5] and b[-1] == 0.0
    i, b, d = M.raten(M.konvex(1.0), 5)
    assert list(i) == [0, 1, 2, 3, 4, 5] and b[-1] == 0.0 and b[0] == pytest.approx(5.0)   # κ(N−0)²/N = N
    i, b, d = M.raten(M.kubisch(4.0), 5)
    assert b[-1] == 0.0 and np.all(b[:-1] > 0)


def test_lebensdauer_n2_von_hand():
    """N = 2, R0 = 2: 1/λ1 = 1/(2 − √2) = (2 + √2)/2 (Summenformel und Eigenwert)."""
    i, b, d = M.raten(M.sis(2.0), 2)
    lam, nu = Q.qsd(b, d)
    assert 1 / lam == pytest.approx((2 + math.sqrt(2)) / 2, abs=1e-12)
    assert Q.lifetime_from_sums(b, d, nu) == pytest.approx((2 + math.sqrt(2)) / 2, abs=1e-12)


@pytest.mark.parametrize("r0", [1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0])
def test_vorfaktor_c_gleicht_der_lyapunov_formel_von_gast_und_van_houdt(r0):
    """README (Literatur): deren Satz 3.1 in einer Dimension, V = −A⁻¹ · B · W / 2 mit 2 A W + Q = 0, gibt denselben Vorfaktor. A, B aus der Drift per Differenzenquotient, Q = Summe der Raten.
    Die Voraussetzung „ein Ruhepunkt, von überall angezogen“ verletzt das SIS: auch x = 0 ist ein Ruhepunkt."""
    m = M.sis(r0)
    xs = M.fixpunkt(m)
    h = 1e-4
    a = (M.drift(m, xs + h) - M.drift(m, xs - h)) / (2 * h)
    b = (M.drift(m, xs + h) - 2 * M.drift(m, xs) + M.drift(m, xs - h)) / h**2
    q = r0 * xs * (1 - xs) + xs
    w = -q / (2 * a)
    assert -(b * w / 2) / a == pytest.approx(Nh.c_koeff(r0), rel=1e-5)
    assert M.drift(m, 0.0) == 0.0 and M.drift(m, xs) == pytest.approx(0.0, abs=1e-12)
