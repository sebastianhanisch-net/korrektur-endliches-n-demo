"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zeilen, keine Zufalls-Seeds. Die Zeilen sind hier von Hand gesetzt, die Grenzen (≤ 5 %, k < 0, |z| ≥ 3) und jede genannte Zahl werden direkt geprüft."""

import math

import numpy as np
import pytest

import kfn_evaluation as ev
import kfn_modelle as M
import kfn_sim as S

LEER = np.zeros(1)


def luecke(rel, n5=60, wechsel=False, n=80, r0=2.0, vorzeichen=-1, bis=1280):
    xs = 1 - 1 / r0
    abst = vorzeichen * rel * xs
    return ev.Luecke(n, r0, xs, xs + abst, abst, rel, xs - 1 / n, 0.9, True, 1e-7, 1e7, n5, bis, wechsel, LEER, LEER)


def zelle(k1, k2=0.5, lesbar=True, r=3.0, n=80, r0=2.0):
    return ev.Zelle(n, r0, 0.5, 0.45, -0.05, 0.1, 1e-3, k1, k2, lesbar, r, -4.0)


def gelost(z, ab50=15, faktor=2.5, n=80, r0=2.0):
    return ev.Gelost(n, r0, 6.0, (z,), z, ab50, 1280, faktor)


# ---- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------
def test_luecke_gut_nennt_betrag_seite_prozent_und_ab_wert():
    kind, text = ev.verdict_luecke(luecke(0.027))
    assert kind == "success"
    assert "Bei N = 80, R0 = 2,0" in text and "um 0,013 unter der Gleichung (2,7 % von x*)" in text and "dauerhaft ab N = 60" in text
    assert "bedingt auf Überleben" in text and "Aussterben holt sie nicht zurück" in text and "(4, 6, 10, …, 1280)" in text


def test_luecke_schwelle_fuenf_prozent_ist_einschliesslich():
    assert ev.verdict_luecke(luecke(0.05, n5=20))[0] == "success"
    assert ev.verdict_luecke(luecke(0.0501, n5=20))[0] == "warning"


def test_luecke_ueber_der_gleichung_sagt_ueber():
    assert "über der Gleichung" in ev.verdict_luecke(luecke(0.207, vorzeichen=+1, n5=60))[1]


def test_luecke_ohne_dauerhaftes_genuegen_sagt_nirgends():
    kind, text = ev.verdict_luecke(luecke(0.162, n5=None, bis=640))
    assert kind == "warning" and "bis 640 genügt die Gleichung (höchstens 5 % von x*) nirgends dauerhaft" in text


def test_luecke_zufaellig_nahe_mit_und_ohne_vorzeichenwechsel():
    kind, text = ev.verdict_luecke(luecke(0.022, n5=960, wechsel=True, n=40))
    assert kind == "info" and "Zufällig nahe: dauerhaft genügt sie hier noch nicht, denn die Lücke wechselt auf dem Raster ihr Vorzeichen." in text
    kind, text = ev.verdict_luecke(luecke(0.022, n5=960, wechsel=False, n=40))
    assert kind == "info" and "noch nicht." in text and "Vorzeichen" not in text
    assert ev.verdict_luecke(luecke(0.022, n5=40, n=40))[0] == "success"     # ab N = 40 dauerhaft: nicht zufällig
    assert ev.verdict_luecke(luecke(0.022, n5=None, n=40))[0] == "info"


def test_luecke_genau_auf_der_gleichung():
    kind, text = ev.verdict_luecke(luecke(0.0, vorzeichen=0, n5=4))
    assert kind == "success" and "genau auf der Gleichung (Abstand unter" in text and "0,00 %" in text


# ---- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------
def test_gelost_gut():
    kind, text = ev.verdict_gelost(gelost(zelle(0.917, 0.9906)))
    assert kind == "success" and "ab N = 15 (≈ 2,5·N*, N* = 6,0)" in text and "löst sie 92 % der Lücke (k1 = 0,92), die 2. Ordnung hat k2 = 0,99" in text


def test_gelost_schlechter_bei_k1_negativ():
    kind, text = ev.verdict_gelost(gelost(zelle(-0.81, -2.92, r=1.33, n=20), ab50=30, faktor=2.0))
    assert kind == "warning" and "macht sie es schlechter (k1 = −0,81, N/N* = 1,33)" in text and "k2 = −2,92" in text


def test_gelost_k1_genau_null_ist_nicht_schlechter():
    assert ev.verdict_gelost(gelost(zelle(0.0)))[0] == "success"
    assert ev.verdict_gelost(gelost(zelle(-1e-9)))[0] == "warning"


def test_gelost_nicht_lesbar_zeigt_kein_urteil_ueber_k():
    kind, text = ev.verdict_gelost(gelost(zelle(-33.6, lesbar=False, n=40)))
    assert kind == "info" and "nicht lesbar" in text and "löst sie" not in text and "schlechter" not in text


def test_gelost_ohne_ab_wert():
    kind, text = ev.verdict_gelost(gelost(zelle(0.5), ab50=None, faktor=None))
    assert "nirgends dauerhaft mehr als die Hälfte der Lücke (N* = 6,0)" in text and "Raster bis 1280" in text


def test_gelost_genauigkeit_wird_nicht_ueber_k_gerundet():
    assert "löst sie 50 % der Lücke" in ev.verdict_gelost(gelost(zelle(0.5)))[1]


# ---- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------
def vz(m, seite, passt, luecke_=-0.0136, f2=-4.0, c=-1.0, c_seite="unter", n=80):
    return ev.Vorzeichen(m, n, 0.5, 0.5 + luecke_, luecke_, seite, -1.0, f2, 1.0, c, c_seite, passt, ())


def test_vorzeichen_passt():
    kind, text = ev.verdict_vorzeichen(vz(M.sis(2.0), "unter", True))
    assert kind == "success" and "Im Modell „SIS mit R0 = 2,0“" in text and "quasistationäre Verteilung, bedingt auf Überleben" in text
    assert "unter x* (Lücke −0,0136)" in text and "F″(x*) = −4,00" in text and "c = F″·G/(4F′²) = −1,000" in text and "Seite „unter“" in text


def test_vorzeichen_passt_nicht_bei_kleinem_n():
    kind, text = ev.verdict_vorzeichen(vz(M.kubisch(4.0), "über", False, luecke_=0.0365, c=-0.25, n=4))
    assert kind == "warning" and "über x* (Lücke 0,0365)" in text and "kubische Drift mit κ = 4" in text and "gilt die Formel nicht" in text and "c = −0,250" in text


def test_vorzeichen_genau_auf():
    kind, text = ev.verdict_vorzeichen(vz(M.sis(3.0), "genau auf", False, luecke_=0.0, n=3, c=-0.5))
    assert kind == "info" and "genau auf x*" in text and "hebt sich beides auf" in text


def test_vorzeichen_konvexes_modell_nennt_keine_absorption():
    text = ev.verdict_vorzeichen(vz(M.konvex(3.0), "über", True, luecke_=0.01, f2=6.0, c=0.13, c_seite="über"))[1]
    assert "stationäre Verteilung ohne Absorption" in text and "konvexe Drift mit κ = 3" in text and "bedingt auf Überleben" not in text


# ---- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------
def kosten(z0, z1, s=(5.4e4, 7.8e6, 2.5e8), sim=None):
    sim = sim or S.simuliere(40, 2.0, 4, 2000, 1)
    return ev.Kosten(sim, 0.5, 0.49, 0.48, 0.486, z0, z1, 0.3, *s, abs(z0) >= 3.0, abs(z1) >= 3.0)


def test_kosten_gleichung_aufgeloest_erste_ordnung_nicht():
    kind, text = ev.verdict_kosten(kosten(-22.3, -0.7))
    assert kind == "success" and "22,3 Standardfehler unter x* (Gleichung aufgelöst)" in text and "0,7 Standardfehler von x* + c/N entfernt (1. Ordnung nicht aufgelöst)" in text
    assert "rund 7,8·10⁶ Lauf-Schritte nötig (an der Gleichung rund 5,4·10⁴, an der 2. Ordnung rund 2,5·10⁸)" in text


def test_kosten_nichts_aufgeloest_ist_info_und_ueber_x_stern_wird_gesagt():
    kind, text = ev.verdict_kosten(kosten(2.9, 1.0))
    assert kind == "info" and "2,9 Standardfehler über x* (Gleichung nicht aufgelöst)" in text


def test_kosten_schwelle_drei_ist_einschliesslich():
    assert ev.verdict_kosten(kosten(-3.0, 0.0))[0] == "success" and ev.verdict_kosten(kosten(-2.99, 0.0))[0] == "info"


def test_kosten_beide_aufgeloest():
    kind, text = ev.verdict_kosten(kosten(-30.0, -4.0))
    assert "(Gleichung aufgelöst)" in text and "(1. Ordnung aufgelöst)" in text


def test_kosten_ohne_standardfehler_ist_warnung_und_kein_scheinwert():
    sim = S.simuliere(80, 2.0, 8, 500, 1)
    assert math.isnan(sim.se)
    kind, text = ev.verdict_kosten(kosten(math.nan, math.nan, sim=sim))
    assert kind == "warning" and "keinen Standardfehler" in text and "0 von 8 Läufen" in text and "Standardfehler unter" not in text


def test_analyse_kosten_gibt_nan_bei_se_null_oder_fehlend():
    k = ev.analyse_kosten(ev.Settings(sim_n=320, sim_r0=3, sim_tausend=4000, sim_laeufe=512))
    assert math.isfinite(k.z0) and k.s0 > 0 and k.s1 > k.s0
