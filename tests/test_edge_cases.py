"""Randfälle (DEMO-PLAYBOOK §12): N = 1 und 2, R0 am Rand der Regler, N* unter 2, Nenner nahe null, zu kurze Simulation, Läufe ohne Messung."""

import math

import numpy as np
import pytest

import kfn_constants as C
import kfn_evaluation as ev
import kfn_modelle as M
import kfn_naeherung as Nh
import kfn_qsd as Q
import kfn_sim as S
from kfn_visualization import build_reihe


def test_n1_hat_nur_einen_zustand():
    """N = 1: einziger Zustand I = 1, b = 0, d = 1; die QSD ist (1), λ1 = 1."""
    i, nu, lam = M.verteilung(M.sis(2.0), 1)
    assert list(nu) == [1.0] and lam == pytest.approx(1.0) and M.mittelwert(M.sis(2.0), 1) == 1.0


@pytest.mark.parametrize("r0", [C.R0_MIN, C.R0_MAX])
def test_n2_an_beiden_rand_r0(r0):
    """N = 2 bei R0 = 1,1 und 10: kleinster Fall mit Vergleich; Verteilung gültig, Mittelwert in [1/2, 1]."""
    z = ev.zelle(2, r0)
    assert 0.5 <= z.mittel <= 1.0 and z.lam > 0


def test_n_stern_kleiner_als_zwei_bei_r0_10():
    """R0 = 10: N* = 110/81 ≈ 1,36 < 2; die Verdikte laufen trotzdem (k-Faktor ab N*)."""
    assert Nh.n_stern(10.0) == pytest.approx(110 / 81)
    s = ev.Settings(r0=10.0, n=2)
    assert ev.verdict_gelost(ev.analyse_gelost(s))[1]
    assert ev.verdict_luecke(ev.analyse_luecke(s))[1]


def test_nenner_nahe_null_ist_nicht_lesbar():
    """R0 = 3, N = 3: E[x] = x* auf 1e-15 ⇒ k ist nicht lesbar; die Seite heißt „genau auf“, nicht „unter“ oder „über“."""
    z = ev.zelle(3, 3.0)
    assert not z.lesbar and ev.seite_von(z.luecke) == "genau auf"
    kind, text = ev.verdict_luecke(ev.analyse_luecke(ev.Settings(r0=3.0, n=3)))
    assert "genau auf der Gleichung" in text
    kind, text = ev.verdict_gelost(ev.analyse_gelost(ev.Settings(r0=3.0, n=3)))
    assert kind == "info" and "nicht lesbar" in text


def test_exakter_nenner_null_gibt_nan_nicht_null():
    assert math.isnan(Nh.k_anteil(0.5, 0.5, 0.45))


def test_lambda_unter_der_lesbarkeitsgrenze_wird_nicht_als_lebensdauer_gezeigt():
    """R0 = 2, N = 80: λ1 ≈ 3·10⁻⁷ (lesbar); N = 640: λ1 liegt im Rauschen, die Anzeige nennt keine Lebensdauer."""
    assert ev.analyse_luecke(ev.Settings(n=40)).lebensdauer is not None
    assert ev.analyse_luecke(ev.Settings(n=640)).lebensdauer is None


def test_simulation_ohne_messung_gibt_nan_und_nicht_null():
    """Läufe kürzer als Einschwingzeit plus ein Messabstand: kein Lauf hat eine Messung; Mittel und Standardfehler sind nan, nie 0."""
    sim = S.simuliere(80, 2.0, 8, 500, 1)
    assert sim.auswertbar == 0 and math.isnan(sim.mittel) and math.isnan(sim.se)
    kind, text = ev.verdict_kosten(ev.Kosten(sim, 0.5, 0.4875, 0.48, 0.486, math.nan, math.nan, math.nan, 1.0, 1.0, 1.0, False, False))
    assert kind == "warning" and "keinen Standardfehler" in text


def test_ausgestorbene_laeufe_werden_gezaehlt():
    """Sehr kleines N, sehr langer Lauf: Läufe sterben aus; `lebend` zählt sie, `auswertbar` nur die Läufe mit mindestens einer Messung."""
    sim = S.simuliere(8, 2.0, 16, 20000, 3)
    assert sim.lebend < sim.laeufe
    assert sim.auswertbar <= sim.laeufe


def test_startzustand_verwendet_banker_rundung():
    """N·x* = 40 bei R0 = 2, N = 80; N = 10, R0 = 2: N·x* = 5; N = 5, R0 = 2: N·x* = 2,5 wird auf 2 gerundet (Banker-Rundung)."""
    assert S.start_zustand(80, 2.0) == 40 and S.start_zustand(10, 2.0) == 5 and S.start_zustand(5, 2.0) == 2


def test_schritte_je_lauf_bleibt_unter_der_gesamtzahl():
    assert ev.schritte_je_lauf(5120, 256) == 20000
    assert ev.schritte_je_lauf(8000, 512) * 512 <= 8_000_000
    assert ev.schritte_je_lauf(4000, 512) * 512 <= 4_000_000


def test_luecke_null_gibt_unbegrenzte_schrittzahl():
    import kfn_kosten as Ko
    assert Ko.schritte_aus_luecke(2.0, 80, 0.0) == float("inf")
    assert ev.gross(float("inf")) == "unbegrenzt viele"


@pytest.mark.parametrize("n", [2, 37, 80, 640])
def test_experiment_2_markiert_das_gewaehlte_n(n):
    """Die Regler-Hilfe zu N sagt zu, dass Experiment 2 das gewählte N markiert, auch wenn es nicht auf dem Raster liegt (2, 37)."""
    G = ev.analyse_gelost(ev.Settings(n=n))
    marken = [t for t in build_reihe(G).data if t.name == f"gewähltes N = {n}"]
    assert len(marken) == 1 and list(marken[0].x) == [n, n, n]
    z = G.aktuell
    erste = z.mittel - (z.xs + Nh.c_koeff(G.r0) / n)
    assert marken[0].y[0] == pytest.approx(abs(z.luecke)) and marken[0].y[1] == pytest.approx(abs(erste), abs=1e-15)


def test_formatierung_kleiner_und_grosser_zahlen():
    assert ev.sci(3.3e-7) == "3,3·10⁻⁷" and ev.sci(2.5e8) == "2,5·10⁸" and ev.sci(9.96e4, 1) == "1,0·10⁵"
    assert ev.klein(0.0002) == "2,0·10⁻⁴" and ev.klein(0.0136) == "0,014"
    assert ev.prozent_klein(0.0002) == "0,02 %" and ev.prozent_klein(0.027) == "2,7 %"
    assert ev.gross(5.4e4) == "5,4·10⁴" and ev.gross(9999.4) == "9999"


def test_raten_ohne_division_durch_null_bei_allen_zustaenden():
    for n in (1, 2, 3, 10):
        for m in (M.sis(1.1), M.konvex(1.0), M.kubisch(4.0)):
            i, b, d = M.raten(m, n)
            assert np.all(np.isfinite(b)) and np.all(d[1:] > 0)
            nu = M.verteilung(m, n)[1]
            assert abs(nu.sum() - 1) < 1e-12
