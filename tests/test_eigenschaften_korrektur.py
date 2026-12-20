"""Eigenschaftstests (ORACLE-PLAYBOOK §5): Invarianten, die für jede Zelle gelten müssen, ohne dass ein Wert vorgegeben wird."""

import numpy as np
import pytest

import kfn_constants as C
import kfn_modelle as M
import kfn_naeherung as Nh
import kfn_qsd as Q

ZELLEN = [(n, r0) for r0 in (1.1, 1.5, 2.0, 5.0, 10.0) for n in (2, 3, 7, 20, 64, 200)]


@pytest.mark.parametrize("n,r0", ZELLEN)
def test_qsd_ist_eine_wahrscheinlichkeitsverteilung_und_lambda_nicht_negativ(n, r0):
    i, nu, lam = M.verteilung(M.sis(r0), n)
    assert nu.sum() == pytest.approx(1.0, abs=1e-12) and nu.min() >= 0.0
    assert lam > -C.LAMBDA_NEGATIV_TOL      # löserabhängig (Rauschen unter 1e-10), nicht „lam > 0“
    assert 1.0 / n <= M.mittelwert(M.sis(r0), n) <= 1.0


@pytest.mark.parametrize("n,r0", [(4, 2.0), (10, 2.0), (20, 1.5), (40, 3.0)])
def test_lesbares_lambda_ist_positiv_und_gleich_der_summenformel(n, r0):
    i, b, d = M.raten(M.sis(r0), n)
    lam, nu = Q.qsd(b, d)
    assert lam >= C.LAMBDA_LESBAR
    assert 1.0 / lam == pytest.approx(Q.lifetime_from_sums(b, d, nu), rel=1e-5)


def test_vorzeichen_von_c_ist_das_vorzeichen_von_f2():
    for m in (M.sis(1.1), M.sis(10.0), M.konvex(1.0), M.konvex(3.0), M.kubisch(4.0), M.kubisch(9.0)):
        f1, f2, g = M.ableitungen(m)
        assert np.sign(Nh.c_allgemein(m)) == np.sign(f2) and g > 0 and f1 < 0   # stabiler Fixpunkt: F′ < 0


def test_sis_formel_aus_der_allgemeinen_ist_die_geschlossene():
    for r0 in (1.2, 1.5, 2.0, 3.0, 7.0):
        assert Nh.c_allgemein(M.sis(r0)) == pytest.approx(Nh.c_koeff(r0), rel=1e-12)


def test_mittelwert_steigt_bei_gleichem_n_mit_r0():
    """Mehr Ansteckung, höherer Mittelwert (bei N = 60, R0 = 1,2 bis 10)."""
    werte = [M.mittelwert(M.sis(r0), 60) for r0 in (1.2, 1.5, 2.0, 3.0, 5.0, 10.0)]
    assert all(a < b for a, b in zip(werte, werte[1:]))


def test_lambda_faellt_mit_n_bei_festem_r0():
    """Größerer Verbund, längere Lebensdauer: λ1 sinkt (R0 = 2, N = 4 bis 40)."""
    lams = [M.verteilung(M.sis(2.0), n)[2] for n in (4, 8, 16, 32, 40)]
    assert all(a > b for a, b in zip(lams, lams[1:]))


def test_kein_zustand_im_modul_gleiche_eingabe_gleiches_ergebnis():
    """Gleiche Eingabe, gleiche Verteilung, auch nach einem Aufruf mit anderem R0 dazwischen (kein versteckter Zustand im Modul)."""
    a = M.mittelwert(M.sis(2.0), 50)
    M.mittelwert(M.sis(3.0), 50)
    assert M.mittelwert(M.sis(2.0), 50) == a
