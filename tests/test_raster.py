"""Gegenprobe jeder Absolutaussage am GANZEN Raster und am Feinraster (DEMO-PLAYBOOK §11a Punkt 1, 2, 5).

Raster = 7 Werte von R0 (1,1 / 1,2 / 1,5 / 2 / 3 / 5 / 10) × 17 Werte von N (4 bis 1280) = 119 Zellen, davon 105 bis N = 640 (Live-Bereich).
Feinraster = alle ganzen N von 2 bis 300 (bei R0 = 1,1 bis 420). „ab N“ heißt: für alle größeren N der genannten Menge.
Die Zählungen sind in den Handrechnungen (mittelfeld-Planung, 403 Prüfungen) und von zwei unabhängigen Lesern nachgerechnet; hier rechnet der Kern der Demo."""

import json
from functools import lru_cache

import pytest

import kfn_constants as C
import kfn_evaluation as ev
import kfn_freeze as F
import kfn_naeherung as Nh


@lru_cache(maxsize=None)
def raster():
    return F.raster17()


@lru_cache(maxsize=None)
def fein(r0):
    return ev.reihe(r0, range(2, (C.FEIN_N_MAX_R011 if r0 == 1.1 else C.FEIN_N_MAX) + 1))


def alle():
    return [z for zs in raster().values() for z in zs]


def live():
    return [z for z in alle() if z.n <= 640]


def test_raster_hat_119_zellen_davon_105_live():
    assert len(alle()) == 7 * 17 == 119 and len(live()) == 7 * 15 == 105


def test_zaehlungen_ueber_das_ganze_raster():
    """(E > x*, E < x*, k1 > 0, k1 < 0, k2 > k1, k2 < 0): 119 Zellen (21, 98, 89, 30, 77, 34), davon 105 bis N = 640 (21, 84, 75, 30, 63, 34)."""
    assert F.zaehle(alle()) == {"E_ueber": 21, "E_unter": 98, "k1_pos": 89, "k1_neg": 30, "k2_besser": 77, "k2_neg": 34}
    assert F.zaehle(live()) == {"E_ueber": 21, "E_unter": 84, "k1_pos": 75, "k1_neg": 30, "k2_besser": 63, "k2_neg": 34}


def test_unter_den_k_negativen_zellen_sind_fuenf_nicht_lesbar():
    """README: k1 < 0 in 30 Zellen, davon 5 mit E fast genau auf x* (k nicht lesbar); dasselbe fünf bei k2 < 0 (34 Zellen); bei R0 = 1,1 liegt 2·N* über dem Feinraster (N ≤ 420)."""
    nicht = {(z.r0, z.n) for z in alle() if z.k1 < 0 and not z.lesbar}
    assert nicht == {(1.1, 120), (1.1, 160), (1.2, 40), (1.5, 10), (2.0, 6)}
    assert {(z.r0, z.n) for z in alle() if z.k2 < 0 and not z.lesbar} == nicht
    assert sum(1 for z in alle() if z.k1 < 0 and z.lesbar) == 25
    assert 2 * Nh.n_stern(1.1) > C.FEIN_N_MAX_R011 >= 420


def test_k1_negativ_nur_bei_kleinem_n_durch_n_stern_auf_dem_raster():
    assert 1.38 < max(z.r for z in alle() if z.k1 < 0) < 1.39
    assert 1.66 < min(z.r for z in alle() if z.k1 > 0) < 1.67
    assert max(z.r for z in alle() if z.luecke > 0) < 0.68


def test_ab_werte_auf_dem_17_raster():
    """(E < x* ab, k1 ≥ 0,5 ab, k1 ≥ 0,9 ab, genügt ≤ 5 % ab) je R0."""
    erw = {1.1: (160, 480, None, None), 1.2: (60, 160, 960, 960), 1.5: (15, 30, 240, 160), 2.0: (6, 15, 80, 60), 3.0: (4, 6, 40, 20), 5.0: (4, 4, 30, 10), 10.0: (4, 4, 15, 4)}
    for r0, zs in raster().items():
        a = F.ab_werte(zs)
        assert (a["unter"], a["k50"], a["k90"], a["genuegt"]) == erw[r0], r0


def test_bis_n_640_genuegt_bei_r0_1_2_und_1_1_nirgends_dauerhaft():
    for r0 in (1.1, 1.2):
        assert ev.ab_von([z for z in raster()[r0] if z.n <= 640], ev.genuegt) is None


def test_fuenf_zufallstreffer_am_vorzeichenwechsel():
    """Zellen mit höchstens 5 %, die bei größerem N wieder darüber liegen."""
    zufall = sorted((z.r0, z.n) for zs in raster().values() for i, z in enumerate(zs) if ev.genuegt(z) and not all(ev.genuegt(w) for w in zs[i:]))
    assert zufall == [(1.1, 120), (1.1, 160), (1.2, 40), (1.5, 10), (2.0, 6)]


def test_einzelzellen_der_experimente():
    z = ev.zelle(40, 1.2)
    assert z.rel == pytest.approx(0.0223, abs=5e-4) and z.luecke > 0 and z.k1 < -30
    assert ev.zelle(640, 1.1).rel == pytest.approx(0.1616, abs=5e-4)
    assert ev.zelle(40, 3.0).rel == pytest.approx(0.0204, abs=5e-4)
    assert ev.zelle(640, 10.0).rel == pytest.approx(0.0002, abs=5e-5)
    assert ev.zelle(4, 5.0).k1 == pytest.approx(0.93, abs=5e-3)
    assert ev.zelle(20, 1.5).k1 == pytest.approx(-0.81, abs=5e-3) and ev.zelle(20, 1.5).k2 == pytest.approx(-2.92, abs=5e-3)
    assert ev.zelle(20, 1.5).luecke == pytest.approx(-3.56e-2, abs=1e-4) and ev.zelle(20, 1.5).luecke * 20 == pytest.approx(-0.71, abs=5e-3)
    assert ev.zelle(10, 2.0).k1 == pytest.approx(0.13, abs=5e-3) and ev.zelle(10, 2.0).k2 == pytest.approx(-0.99, abs=5e-3)
    assert ev.zelle(80, 2.0).luecke == pytest.approx(-1.364e-2, abs=1e-5) and ev.zelle(80, 2.0).rel == pytest.approx(0.027, abs=5e-4)
    assert ev.zelle(240, 2.0).rel == pytest.approx(0.0086, abs=5e-5) and ev.zelle(20, 2.0).rel == pytest.approx(0.113, abs=5e-4)


def test_relative_luecke_waechst_zuerst():
    """R0 = 1,5: 6,1 % bei N = 15, 0,96 % bei N = 640; R0 = 2: 12,2 % (N = 15), 2,7 % (80), 0,9 % (240)."""
    assert [round(100 * ev.zelle(n, 1.5).rel, 1) for n in (15,)] == [6.1] and 100 * ev.zelle(640, 1.5).rel == pytest.approx(0.96, abs=0.01)
    assert [round(100 * ev.zelle(n, 2.0).rel, 1) for n in (15, 80, 240)] == [12.2, 2.7, 0.9]


def test_n_mal_luecke_naehert_sich_c_und_ist_nicht_monoton():
    for r0, erw_c in ((1.5, -2.0), (2.0, -1.0), (3.0, -0.5)):
        assert ev.zelle(640, r0).n_luecke == pytest.approx(erw_c, rel=0.03) and abs(ev.zelle(640, r0).n_luecke - erw_c) < abs(ev.zelle(160, r0).n_luecke - erw_c)
    assert [round(ev.zelle(640, r0).n_luecke, 3) for r0 in (1.5, 2.0, 3.0)] == [-2.05, -1.01, -0.502]


def test_feinraster_vorzeichen_und_reichweite():
    letzt = {r0: max((z.n for z in fein(r0) if z.luecke >= -C.VORZEICHEN_TOL), default=None) for r0 in C.RASTER_R0}
    assert letzt == {1.1: 141, 1.2: 43, 1.5: 11, 2.0: 5, 3.0: 3, 5.0: 2, 10.0: None}
    for r0, n in letzt.items():
        if n is not None:
            assert all(z.luecke < -C.VORZEICHEN_TOL for z in fein(r0) if z.n > n)
    assert max(z.r for r0 in C.RASTER_R0 for z in fein(r0) if z.luecke >= -C.VORZEICHEN_TOL) < 1.07
    kneg = {r0: max((z.r for z in fein(r0) if z.k1 < 0), default=0.0) for r0 in C.RASTER_R0}
    for r0, erw in {1.1: 1.558, 1.2: 1.561, 1.5: 1.533, 2.0: 1.500, 3.0: 1.333, 5.0: 1.067, 10.0: 0.0}.items():
        assert kneg[r0] == pytest.approx(erw, abs=2e-3), r0
    assert max(kneg.values()) < 1.6


def test_feinraster_ab_werte():
    k50 = {1.2: 129, 1.5: 30, 2.0: 12, 3.0: 6, 5.0: 4, 10.0: 3}
    k90 = {1.5: 175, 2.0: 69, 3.0: 34, 5.0: 21, 10.0: 15}
    n5 = {1.5: 139, 2.0: 48, 3.0: 19, 5.0: 9, 10.0: 2}
    for r0, n in k50.items():
        assert ev.ab_von(fein(r0), lambda z: z.k1 >= 0.5) == n and 1.9 <= n / Nh.n_stern(r0) <= 2.25
    for r0, n in k90.items():
        assert ev.ab_von(fein(r0), lambda z: z.k1 >= 0.9) == n and 11.0 <= n / Nh.n_stern(r0) <= 11.8
    for r0, n in n5.items():
        assert ev.ab_von(fein(r0), ev.genuegt) == n
    assert ev.ab_von(fein(1.2), ev.genuegt) is None and ev.ab_von(fein(1.1), ev.genuegt) is None   # bis N = 300 bzw. 420 nicht erreicht


def test_n_luecke_unter_c_ab_und_maximum_des_betrags():
    erw = {1.5: (44, 81), 2.0: (17, 30), 3.0: (8, 14), 5.0: (5, 8), 10.0: (3, 5)}
    for r0, (n_ab, n_max) in erw.items():
        zs = fein(r0)
        c = Nh.c_koeff(r0)
        assert ev.ab_von(zs, lambda z: z.n_luecke < c) == n_ab
        assert max(zs, key=lambda z: abs(z.n_luecke)).n == n_max


def test_fuenf_ganze_n_unterhalb_des_ab_haben_hoechstens_5_prozent():
    assert sum(1 for z in fein(1.5) if ev.genuegt(z) and z.n < 139) == 5 and sum(1 for z in fein(2.0) if ev.genuegt(z) and z.n < 48) == 2


def test_k1_liegt_knapp_unter_n_durch_n_plus_n_stern():
    for r0 in (1.5, 2.0, 3.0):
        for mult in (9, 13, 16):
            n = int(round(mult * Nh.n_stern(r0)))
            z = ev.zelle(n, r0)
            assert 0 < n / (n + Nh.n_stern(r0)) - z.k1 < 0.04


def test_lambda_zaehlungen_auf_dem_raster():
    """λ1 aus der Eigenzerlegung: 45 von 119 Zellen unter 1e-10 und 50 unter 1e-8 (Rauschgrenze, ab der die App keine Lebensdauer zeigt); kein λ1 unter −1e-10."""
    lams = [z.lam for z in alle()]
    assert sum(1 for x in lams if x < 1e-10) == 45 and sum(1 for x in lams if x < 1e-8) == 50
    assert min(lams) > -C.LAMBDA_NEGATIV_TOL


def test_eingefrorene_datei_stimmt_mit_der_rechnung():
    """`kfn_freeze.py --check`: die JSON-Datei gleicht einer frischen Rechnung auf 1e-9 relativ (λ1 unter 1e-8 ausgenommen)."""
    assert F.pruefe() == []


def test_eingefrorene_zaehlungen_gleichen_dem_raster():
    fr = json.loads((F.ZIEL).read_text(encoding="utf-8"))
    assert fr["zaehlungen"]["119"] == F.zaehle(alle()) and fr["zaehlungen"]["105"] == F.zaehle(live())
    assert 1.38 < fr["k1_neg_max_r_raster"] < 1.39 and 1.55 < fr["fein"]["k1_neg_max_r"] < 1.57
    for r0, zs in raster().items():
        assert fr["ab"][f"{r0:.1f}"] == F.ab_werte(zs)
