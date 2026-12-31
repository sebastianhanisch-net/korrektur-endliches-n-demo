"""Belege für die Zahlen der README und der App-Texte, soweit sie nicht schon in test_raster.py (Raster, Feinraster, Zählungen) stehen.

Alle Zahlen dieser Datei: zeitstetiges SIS (und zwei Kontrollmodelle), exakte quasistationäre Verteilung (bedingt auf Überleben), Genesungsrate 1, R0 und N wie genannt.
Exakte Zahlen sind ohne Zufall und mit der genannten Genauigkeit belegt; Simulationszahlen stehen als Verteilung über feste Zufalls-Seeds, nie als einzelner Seed."""

import json
from pathlib import Path

import numpy as np
import pytest

import kfn_constants as C
import kfn_evaluation as ev
import kfn_freeze as F
import kfn_kosten as Ko
import kfn_modelle as M
import kfn_naeherung as Nh
import kfn_qsd as Q

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def richardson(m, n1):
    """c aus zwei N (n1 und 2·n1): 2·g(2n1) − g(n1) mit g(N) = N·(E − x*) hebt den 1/N-Term der Entwicklung auf."""
    xs = M.fixpunkt(m)
    return 2 * 2 * n1 * (M.mittelwert(m, 2 * n1) - xs) - n1 * (M.mittelwert(m, n1) - xs)


# ---- Herleitung gegen exakte Rechnung --------------------------------------------------------------------------------------------------------
def test_n_mal_luecke_naehert_sich_c_und_n_quadrat_mal_fehler_d():
    """SIS, N = 640: N·(E − x*) = −2,05 / −1,01 / −0,502 gegen c = −2 / −1 / −0,5; N²·(E − a1) = −31,7 / −6,12 / −1,51 gegen d = −30 / −6 / −1,5 (R0 = 1,5 / 2 / 3)."""
    for r0, g, f, d in ((1.5, -2.05, -31.7, -30.0), (2.0, -1.01, -6.12, -6.0), (3.0, -0.502, -1.51, -1.5)):
        z = ev.zelle(640, r0)
        assert z.n_luecke == pytest.approx(g, abs=6e-4)
        assert 640**2 * (z.mittel - Nh.naeherungen(r0, 640)[1]) == pytest.approx(f, abs=0.05)
        assert Nh.d_koeff(r0) == pytest.approx(d, abs=1e-12)


def test_richardson_der_sis_koeffizienten():
    """Aus der exakten Rechnung bei N = 320 und 640 (R0 = 2): c auf 1e-4, d/N²-Term über die Reihe der Näherung."""
    assert richardson(M.sis(2.0), 320) == pytest.approx(-1.0, abs=5e-4)
    assert richardson(M.sis(3.0), 320) == pytest.approx(-0.5, abs=5e-4)


# ---- Kontrollmodelle (Experiment 3) -----------------------------------------------------------------------------------------------------------
def test_konvexe_drift_c_und_seite():
    """Konvexe Drift F = κ(1−x)² − x (ohne Absorption, kein Befall): c = +0,0764 (κ = 1), +0,1306 (κ = 3); Richardson aus N = 80 und 160 liegt 9·10⁻⁷ bzw. 3·10⁻⁶ daneben; E > x* für alle N = 2 bis 300."""
    for kap, c, tol in ((1.0, 0.0764, 2e-6), (3.0, 0.1306, 5e-6)):
        m = M.konvex(kap)
        assert Nh.c_allgemein(m) == pytest.approx(c, abs=5e-5)
        assert abs(richardson(m, 80) - Nh.c_allgemein(m)) < tol
        assert all(M.mittelwert(m, n) > M.fixpunkt(m) for n in range(2, 301))


def test_kubische_drift_c_und_seite():
    """Kubische Drift κ = 4 (x* = 1/2, F″ = −4): c = −0,25; Richardson aus N = 320 und 640 liegt 3,9·10⁻⁵ daneben; E ≥ x* für N = 2 bis 5, darunter für N = 6 bis 300."""
    m = M.kubisch(4.0)
    assert Nh.c_allgemein(m) == pytest.approx(-0.25, abs=1e-14)
    assert abs(richardson(m, 320) + 0.25) == pytest.approx(3.9e-5, abs=5e-6)
    xs = M.fixpunkt(m)
    assert [n for n in range(2, 301) if M.mittelwert(m, n) >= xs - 1e-12] == [2, 3, 4, 5]


def test_sis_r0_1_5_ueber_x_stern_bis_n_11():
    m = M.sis(1.5)
    xs = M.fixpunkt(m)
    assert [n for n in range(2, 301) if M.mittelwert(m, n) >= xs - 1e-12] == list(range(2, 12))


# ---- Aussterben, λ1, Lebensdauer ---------------------------------------------------------------------------------------------------------------
def test_lambda_werte_bei_r0_2():
    """λ1 (R0 = 2) = 0,085 (N = 10), 0,015 (20), 4,9·10⁻⁴ (40), 3,3·10⁻⁷ (80)."""
    erw = {10: 0.0845, 20: 0.0152, 40: 4.906e-4, 80: 3.283e-7}
    for n, lam in erw.items():
        assert ev.zelle(n, 2.0).lam == pytest.approx(lam, rel=2e-3)


def test_lebensdauer_n_40_r0_2_in_genesungszeiten():
    assert 1.0 / ev.zelle(40, 2.0).lam == pytest.approx(2038.2, abs=0.1)


def test_lebensdauer_nur_ab_lesbarem_lambda():
    assert ev.analyse_luecke(ev.Settings(n=40)).lebensdauer is not None
    assert ev.analyse_luecke(ev.Settings(n=80)).lebensdauer == pytest.approx(1.0 / 3.2835e-7, rel=1e-3)     # λ1 = 3,3·10⁻⁷ noch lesbar
    assert ev.zelle(160, 2.0).lam < C.LAMBDA_LESBAR and ev.analyse_luecke(ev.Settings(n=160)).lebensdauer is None


# ---- Kosten --------------------------------------------------------------------------------------------------------------------------------
def test_schritte_aus_der_exakten_luecke():
    """R0 = 2, z = 3, Lauf-Schritte insgesamt aus der exakten Lücke: N = 80: 5,4·10⁴ / 7,8·10⁶ / 2,5·10⁸ (Gleichung / 1. / 2. Ordnung); 2. Ordnung 2,3·10¹⁰ (N = 160), 1,7·10¹² (320), 1,1·10¹⁴ (640)."""
    def s(n, o):
        return Ko.schritte_exakt(2.0, n, ev.zelle(n, 2.0).mittel, o)
    assert [round(s(80, o) / 10 ** int(np.floor(np.log10(s(80, o)))), 1) for o in (0, 1, 2)] == [5.4, 7.8, 2.5]
    assert round(s(160, 2) / 1e10, 1) == 2.3 and round(s(320, 2) / 1e12, 1) == 1.7 and round(s(640, 2) / 1e14, 1) == 1.1
    faktoren = [s(2 * n, 2) / s(n, 2) for n in (80, 160, 320)]
    assert [round(f) for f in faktoren] == [91, 73, 68]


def test_schrittzahlformeln_und_koeffizienten():
    """Führungsordnung: 10,1·N² (Gleichung), 0,28·N⁴ (1. Ordnung); N = 80: 6,5·10⁴ bzw. 1,2·10⁷."""
    assert Ko.schritte_formel(2.0, 80, 0) / 80**2 == pytest.approx(10.125) and Ko.schritte_formel(2.0, 80, 1) / 80**4 == pytest.approx(0.28125)
    assert Ko.schritte_formel(2.0, 80, 0) == pytest.approx(6.5e4, rel=5e-3) and Ko.schritte_formel(2.0, 80, 1) == pytest.approx(1.2e7, rel=5e-2)


def test_standardfehler_der_simulation_liegt_15_prozent_ueber_dem_modell(zwanzig_seeds):
    """N = 80, R0 = 2, 5,12·10⁶ Lauf-Schritte: Modell (Führungsordnung) 4,7·10⁻⁴; Mittel der 20 Zufalls-Seeds 5,4·10⁻⁴ (Spanne 4,9 bis 5,8·10⁻⁴), also rund 15 % darüber und die Schrittzahlen um rund 30 % zu klein."""
    steht = "im Mittel der Zufalls-Seeds 1 bis 20 liegt der Standardfehler der Simulation bei N = 80 mit 5,4 · 10⁻⁴ etwa 15 % über dem Modell (4,7 · 10⁻⁴), die Schrittzahlen sind also um rund 30 % zu klein"
    assert steht in README
    modell = np.sqrt(2 * (1 / (2.0 * 80)) * (1 / (2.0 - 1)) * Ko.lambda_gesamt(80, 2.0) / 5_120_000)
    se = np.array([k.sim.se for k in zwanzig_seeds])
    assert round(modell * 1e4, 1) == 4.7 and round(se.mean() * 1e4, 1) == 5.4 and 4.8e-4 < se.min() and se.max() < 5.9e-4
    assert 1.13 < se.mean() / modell < 1.17 and 1.28 < (se.mean() / modell) ** 2 < 1.36


def test_lambda_zerlegung_hat_absoluten_fehler_von_etwa_3e_14_und_ist_unter_1e_13_rauschen():
    """Dichte Eigenzerlegung gegen die Summenformel 1/Lebensdauer (R0 = 2, N = 80 und 120; R0 = 3, N = 60; R0 = 1,5, N = 200): absoluter Fehler höchstens 5·10⁻¹⁴, relativ 7·10⁻⁸ bis 2·10⁻⁴;
    bei N = 200 und 300 (R0 = 2) ist λ1 = 4·10⁻¹⁴ Rauschen (die Summenformel gibt unter 10⁻¹⁶)."""
    for n, r0 in ((80, 2.0), (120, 2.0), (60, 3.0), (200, 1.5)):
        _, b, d = M.raten(M.sis(r0), n)
        lam, nu = Q.qsd(b, d)
        summe = 1.0 / Q.lifetime_from_sums(b, d, nu)
        assert lam >= C.LAMBDA_LESBAR if n == 80 else lam > 1e-12
        assert abs(lam - summe) < 5e-14 and abs(lam - summe) > 1e-15
    for n in (200, 300):
        _, b, d = M.raten(M.sis(2.0), n)
        lam, nu = Q.qsd(b, d)
        assert 1.0 / Q.lifetime_from_sums(b, d, nu) < 1e-16 and 1e-14 < lam < 1e-13


def test_formel_liegt_bei_n_80_das_anderthalbfache_ueber_der_exakten_luecke():
    """Die Formel (Führungsordnung auch in der Lücke) nennt bei N = 80 rund das 1,5-Fache der Lauf-Schritte der Rechnung aus der exakten Lücke: 1,15·10⁷ gegen 7,8·10⁶, Verhältnis 0,68."""
    exakt = Ko.schritte_exakt(2.0, 80, ev.zelle(80, 2.0).mittel, 1)
    assert 0.65 < exakt / Ko.schritte_formel(2.0, 80, 1) < 0.72


# ---- Simulation: Verteilung über feste Zufalls-Seeds ------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def zwanzig_seeds():
    return [ev.analyse_kosten(ev.Settings(sim_seed=s)) for s in range(1, 21)]


def test_voreinstellung_ueber_20_zufalls_seeds(zwanzig_seeds):
    """N = 80, R0 = 2, 256 Läufe × 20 000 Schritte (5,1·10⁶ Lauf-Schritte), Zufalls-Seeds 1 bis 20: die Gleichung wird in jedem Seed aufgelöst (|z| 20,9 bis 28,1), die 1. Ordnung nur in 1 von 20,
    die Simulation trifft die exakte QSD (|z| höchstens 2,4); der Mittelwert von z gegen x* + c/N liegt bei −2,0 (erwartet −2,0 aus der Lücke zwischen a1 und exakt)."""
    z0 = np.array([k.z0 for k in zwanzig_seeds])
    z1 = np.array([k.z1 for k in zwanzig_seeds])
    zex = np.array([k.zex for k in zwanzig_seeds])
    assert np.all(z0 < -20) and -28.2 < z0.min() < -28.0 and -21.0 < z0.max() < -20.8
    assert int(np.sum(np.abs(z1) >= C.Z_AUFGELOEST)) == 1 and int(np.sum(z1 < 0)) == 19
    assert np.abs(zex).max() == pytest.approx(2.38, abs=0.01) and -2.1 < z1.mean() < -1.85
    a1_luecke = ev.zelle(80, 2.0).mittel - Nh.naeherungen(2.0, 80)[1]
    erwartet = a1_luecke / np.mean([k.sim.se for k in zwanzig_seeds])
    assert z1.mean() == pytest.approx(erwartet, abs=0.15)


def test_erste_ordnung_bei_den_seeds_21_bis_120():
    """Gleiche Einstellungen, Zufalls-Seeds 21 bis 120: die 1. Ordnung ist in 23 von 100 Seeds aufgelöst (|z| ≥ 3), also deutlich öfter als bei den Seeds 1 bis 20."""
    z1 = np.array([ev.analyse_kosten(ev.Settings(sim_seed=s)).z1 for s in range(21, 121)])
    assert int(np.sum(np.abs(z1) >= C.Z_AUFGELOEST)) == 23
    assert "Zufalls-Seeds 1 bis 20: **1 von 20**, Zufalls-Seeds 21 bis 120: **23 von 100**" in README


def test_antwortabsatz_der_readme_nennt_die_grenze_bei_r0_1_1():
    """R0 = 1,1: auf dem 17-N-Raster mehr als die Hälfte der Lücke dauerhaft ab N = 480, das sind rund 2,1·N*."""
    assert ev.eingefroren()["ab"]["1.1"]["k50"] == 480 and round(480 / Nh.n_stern(1.1), 1) == 2.1
    assert "bei R0 = 1,1 auf dem Raster ab N = 480, etwa 2,1 · N*" in README


def test_voreinstellung_bei_zufalls_seed_4711():
    """Zufalls-Seed 4711 (Voreinstellung der App): z gegen x* −22,3, gegen x* + c/N −0,7, gegen exakt +1,3."""
    k = ev.analyse_kosten(ev.Settings())
    assert (round(k.z0, 1), round(k.z1, 1), round(k.zex, 1)) == (-22.3, -0.7, 1.3)
    assert k.sim.lauf_schritte == 5_120_000 and (k.sim.laeufe, k.sim.schritte_je_lauf) == (256, 20000)


def test_gegenfall_eingefroren():
    """N = 80, R0 = 2, 64 Läufe × 300 000 Schritte = 1,9·10⁷ Lauf-Schritte, Zufalls-Seed 13579: z gegen x* −53,2; gegen x* + c/N −3,6 (aufgelöst, aber nicht in jedem Seed); gegen exakt +0,95."""
    fr = json.loads(F.ZIEL.read_text(encoding="utf-8"))["gegenfall"]
    assert fr["lauf_schritte"] == 19_200_000 and fr["seed"] == 13579
    assert round(fr["z_xs"], 1) == -53.2 and round(fr["z_a1"], 1) == -3.6 and round(fr["z_exakt"], 2) == 0.95
    assert fr["lauf_schritte"] > C.SIM_TAUSEND_MAX * 1000     # zu teuer für die Live-Regel
    assert fr["exakt"] == pytest.approx(ev.zelle(80, 2.0).mittel, abs=1e-12)
