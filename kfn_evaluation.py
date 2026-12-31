"""Kennzahlen, Zellen des Rasters, Auswertung der vier Experimente und alle Verdikte (reine Funktionen: `verdict_*(...) -> (Art, Text)`).

Begriffe (jede Aussage nennt sie mit): *Mittelwert* heißt hier immer der Mittelwert des Anteils der Befallenen x = I/N **der noch laufenden Epidemien**
(quasistationär, bedingt auf Überleben; zeitstetiges SIS, gut durchmischt, Genesung exponentiell mit Rate 1); *Gleichung* ist dx/dt = R0·x(1−x) − x mit dem
Fixpunkt x* = 1 − 1/R0; *Lücke* ist E[x] − x*; *k* ist der gelöste Anteil der Lücke (kfn_naeherung.k_anteil).
"""

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import kfn_constants as C
import kfn_kosten as Ko
import kfn_modelle as M
import kfn_naeherung as Nh
import kfn_qsd as Q
import kfn_sim as S


# ---- Darstellung ----------------------------------------------------------------------------------------------------------------------------
_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def zahl(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",").replace("-", "−")


def prozent(anteil: float, stellen: int = 1) -> str:
    """Anteil (0,05 = 5 %) als Prozentzahl mit Komma."""
    return f"{100.0 * anteil:.{stellen}f}".replace(".", ",") + " %"


def sci(x: float, stellen: int = 1) -> str:
    """Zahl in der Form 3,3·10⁻⁷ (für sehr große und sehr kleine Zahlen)."""
    if x == 0.0 or not math.isfinite(x):
        return zahl(x, stellen)
    exponent = int(math.floor(math.log10(abs(x))))
    mantisse = x / 10.0**exponent
    if round(abs(mantisse), stellen) >= 10.0:
        mantisse /= 10.0
        exponent += 1
    return f"{zahl(mantisse, stellen)}·10{str(exponent).translate(_SUP)}"


def klein(x: float) -> str:
    """Kleine Beträge: ab 10⁻³ mit drei Nachkommastellen, darunter als Zehnerpotenz (sonst stünde dort 0,000)."""
    return zahl(x, 3) if abs(x) >= 1e-3 else sci(x, 1)


def prozent_klein(anteil: float) -> str:
    """Prozent mit einer Nachkommastelle, unter 0,5 % mit zwei (sonst stünde dort 0,0 %)."""
    return prozent(anteil, 2 if abs(anteil) < 0.005 else 1)


def gross(x: float) -> str:
    """Lauf-Schritte und ähnliche große Zahlen: unter 10 000 ganzzahlig, sonst als Zehnerpotenz."""
    if not math.isfinite(x):
        return "unbegrenzt viele"
    return f"{round(x):d}" if abs(x) < 1e4 else sci(x, 1)


def dauer_text(x: float) -> str:
    """Lebensdauer in Genesungszeiten: unter 100 mit einer Nachkommastelle, sonst als Zehnerpotenz bzw. ganze Zahl."""
    return zahl(x, 1) if x < 100 else gross(x)


def r0_text(r0: float) -> str:
    return zahl(r0, 1)


# ---- Einstellungen ----------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    r0: float = C.DEFAULT_R0
    n: int = C.DEFAULT_N
    modell: int = C.DEFAULT_MODELL
    sim_n: int = C.DEFAULT_SIM_N
    sim_r0: int = C.DEFAULT_SIM_R0
    sim_tausend: int = C.DEFAULT_SIM_TAUSEND
    sim_laeufe: int = C.DEFAULT_SIM_LAEUFE
    sim_seed: int = C.DEFAULT_SIM_SEED


def modell_von(settings: Settings) -> M.Modell:
    return {C.MODELL_SIS: lambda: M.sis(settings.r0), C.MODELL_KONVEX_1: lambda: M.konvex(1.0), C.MODELL_KONVEX_3: lambda: M.konvex(3.0),
            C.MODELL_KUBISCH: lambda: M.kubisch(4.0)}[settings.modell]()


# ---- Zellen -----------------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Zelle:
    n: int
    r0: float
    xs: float
    mittel: float
    luecke: float        # E[x] − x*
    rel: float           # |E[x] − x*| / x*
    lam: float           # kleinster Eigenwert λ1 (nur ab C.LAMBDA_LESBAR lesbar)
    k1: float
    k2: float
    lesbar: bool         # k1 und k2 sind lesbar (kfn_naeherung.k_lesbar)
    r: float             # N/N*
    n_luecke: float      # N·(E[x] − x*)


@lru_cache(maxsize=4096)
def zelle(n: int, r0: float) -> Zelle:
    """Eine Zelle (N, R0): exakte QSD, Lücke zur Gleichung, gelöster Anteil der 1. und 2. Ordnung."""
    i, nu, lam = M.verteilung(M.sis(r0), n)
    mittel = Q.mittel_anteil(nu, i, n)
    xs, a1, a2 = Nh.naeherungen(r0, n)
    luecke = mittel - xs
    return Zelle(n, r0, xs, mittel, luecke, abs(luecke) / xs, float(lam), Nh.k_anteil(mittel, xs, a1), Nh.k_anteil(mittel, xs, a2), Nh.k_lesbar(mittel, xs, a1),
                 n / Nh.n_stern(r0), n * luecke)


def reihe(r0: float, ns=C.RASTER_N) -> tuple[Zelle, ...]:
    return tuple(zelle(n, r0) for n in ns)


def ab_von(zellen, pred):
    """Kleinstes N der Liste, ab dem `pred` für alle größeren N der Liste gilt (None, wenn schon das letzte nicht). „ab N“ heißt immer: für alle größeren N der Liste."""
    for i in range(len(zellen)):
        if all(pred(z) for z in zellen[i:]):
            return zellen[i].n
    return None


def genuegt(z: Zelle) -> bool:
    return z.rel <= C.GENUEGT_SCHWELLE


def seite_von(luecke: float) -> str:
    """„unter“, „über“ oder „genau auf“ x*."""
    if abs(luecke) <= C.VORZEICHEN_TOL:
        return "genau auf"
    return "unter" if luecke < 0 else "über"


@lru_cache(maxsize=1)
def eingefroren() -> dict:
    """Eingefrorene Zahlen (Raster bis N = 1280, Zählungen, Gegenfall der Simulation); Erzeuger und Prüfung: kfn_freeze.py."""
    return json.loads((Path(__file__).resolve().parent / C.FROZEN_FILE).read_text(encoding="utf-8"))


def eingefroren_ab(r0: float) -> dict | None:
    """Die „ab N“-Werte des 17-N-Rasters für einen der sieben Raster-R0, sonst None."""
    return eingefroren()["ab"].get(f"{r0:.1f}") if r0 in C.RASTER_R0 else None


# ---- Experiment 1: wie weit liegt die Gleichung daneben? -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Luecke:
    n: int
    r0: float
    xs: float
    mittel: float
    luecke: float
    rel: float
    a1: float
    k1: float
    k1_lesbar: bool
    lam: float
    lebensdauer: float | None      # 1/λ1 in Genesungsdauern, nur wenn λ1 ≥ C.LAMBDA_LESBAR
    n5: int | None                 # „genügt dauerhaft ab N“ auf dem Raster
    raster_bis: int                # 640 (live) oder 1280 (eingefroren, nur die sieben Raster-R0)
    wechsel: bool                  # die Lücke wechselt auf dem Raster das Vorzeichen
    zustaende: np.ndarray
    wahrsch: np.ndarray


def analyse_luecke(settings: Settings) -> Luecke:
    z = zelle(settings.n, settings.r0)
    i, nu, lam = M.verteilung(M.sis(settings.r0), settings.n)
    rz = reihe(settings.r0)
    fr = eingefroren_ab(settings.r0)
    n5, bis = (fr["genuegt"], 1280) if fr is not None else (ab_von(rz, genuegt), 640)
    _xs, a1, _a2 = Nh.naeherungen(settings.r0, settings.n)
    wechsel = any(w.luecke > 0 for w in rz) and any(w.luecke < 0 for w in rz)
    lebensdauer = 1.0 / z.lam if z.lam >= C.LAMBDA_LESBAR else None
    return Luecke(settings.n, settings.r0, z.xs, z.mittel, z.luecke, z.rel, a1, z.k1, z.lesbar, z.lam, lebensdauer, n5, bis, wechsel, i, nu)


def verdict_luecke(L: Luecke) -> tuple[str, str]:
    """Verdikt der Kernfrage (Experiment 1): Seite und Größe der Lücke, 5-%-Regel mit „dauerhaft“, Zusatz bei zufälliger Nähe, Grenze der Korrektur."""
    seite = seite_von(L.luecke)
    if seite == "genau auf":
        lage = f"genau auf der Gleichung (Abstand unter {sci(C.VORZEICHEN_TOL, 0)}, {prozent_klein(L.rel)} von x*)"
    else:
        lage = f"um {klein(abs(L.luecke))} {seite} der Gleichung ({prozent_klein(L.rel)} von x*)"
    kopf = (f"Bei N = {L.n}, R0 = {r0_text(L.r0)} liegt der Mittelwert der noch laufenden Epidemien (quasistationär, bedingt auf Überleben) {lage}. ")
    if L.n5 is None:
        dauer = f"Auf dem N-Raster bis {L.raster_bis} genügt die Gleichung (höchstens 5 % von x*) nirgends dauerhaft."
    else:
        dauer = f"Auf dem N-Raster (4, 6, 10, …, {L.raster_bis}) genügt die Gleichung (höchstens 5 % von x*) dauerhaft ab N = {L.n5}."
    nah = L.rel <= C.GENUEGT_SCHWELLE
    zufaellig = nah and (L.n5 is None or L.n < L.n5)
    ende = " Die 1/N-Korrektur betrifft nur diesen Mittelwert, das Aussterben holt sie nicht zurück."
    if zufaellig:
        zusatz = " Zufällig nahe: dauerhaft genügt sie hier noch nicht" + (", denn die Lücke wechselt auf dem Raster ihr Vorzeichen." if L.wechsel else ".")
        return "info", kopf + dauer + zusatz + ende
    return ("success" if nah else "warning"), kopf + dauer + ende


# ---- Experiment 2: wie viel macht die Korrektur gut? ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Gelost:
    n: int
    r0: float
    n_stern: float
    zellen: tuple[Zelle, ...]
    aktuell: Zelle
    ab50: int | None            # k1 ≥ 0,5 für alle größeren N des Rasters (bis 640 live; für die sieben Raster-R0 bis 1280 eingefroren)
    ab50_bis: int
    faktor: float | None        # ab50 / N*


def analyse_gelost(settings: Settings) -> Gelost:
    rz = reihe(settings.r0)
    fr = eingefroren_ab(settings.r0)
    ab50, bis = (fr["k50"], 1280) if fr is not None else (ab_von(rz, lambda z: z.k1 >= 0.5), 640)
    ns = Nh.n_stern(settings.r0)
    return Gelost(settings.n, settings.r0, ns, rz, zelle(settings.n, settings.r0), ab50, bis, None if ab50 is None else ab50 / ns)


def verdict_gelost(G: Gelost) -> tuple[str, str]:
    """Verdikt Experiment 2: ab wo löst die 1. Ordnung mehr als die Hälfte der Lücke, und was passiert beim gewählten N (schlechter heißt k < 0)."""
    if G.ab50 is None:
        ab = f"Auf dem N-Raster bis {G.ab50_bis} löst die 1. Ordnung nirgends dauerhaft mehr als die Hälfte der Lücke (N* = {zahl(G.n_stern, 1)})."
    else:
        ab = (f"Auf dem N-Raster löst die 1. Ordnung ab N = {G.ab50} (≈ {zahl(G.faktor, 1)}·N*, N* = {zahl(G.n_stern, 1)}) für alle größeren Rasterwerte "
              "mehr als die Hälfte der Lücke.")
    z = G.aktuell
    if not z.lesbar:
        jetzt = (f" Bei N = {G.n} liegt der Mittelwert so nahe an x*, dass k nicht lesbar ist (die Lücke wechselt dort ihr Vorzeichen; k1 = {zahl(z.k1, 1)}).")
        return "info", ab + jetzt
    if z.k1 < 0:
        jetzt = f" Bei N = {G.n} macht sie es schlechter (k1 = {zahl(z.k1)}, N/N* = {zahl(z.r, 2)}), die 2. Ordnung hat k2 = {zahl(z.k2)}."
        return "warning", ab + jetzt
    jetzt = f" Bei N = {G.n} löst sie {prozent(z.k1, 0)} der Lücke (k1 = {zahl(z.k1)}), die 2. Ordnung hat k2 = {zahl(z.k2)}."
    return "success", ab + jetzt


def zaehlzeile() -> str:
    """Die eingefrorene Zählzeile über das ganze Raster (7 R0 × 17 N = 119 Zellen) aus der JSON-Datei."""
    zz = eingefroren()["zaehlungen"]
    a, b = zz["119"], zz["105"]
    return (f"Auf dem festen Raster (7 Werte von R0 × 17 Werte von N = 119 Zellen) liegt k1 in {a['k1_neg']} Zellen unter 0 (alle bei N/N* ≤ {zahl(eingefroren()['k1_neg_max_r_raster'], 2)}; "
            f"auf allen ganzen N dieser sieben R0 bis {zahl(eingefroren()['fein']['k1_neg_max_r'], 2)}), k2 in {a['k2_neg']} Zellen (davon {b['k2_neg']} bis N = 640, dem Live-Bereich: 105 Zellen).")


# ---- Experiment 3: das Vorzeichen ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Vorzeichen:
    modell: M.Modell
    n: int
    xs: float
    mittel: float
    luecke: float
    seite: str
    f1: float
    f2: float
    g: float
    c: float
    c_seite: str          # „unter“ oder „über“: die Seite, die die Krümmung für großes N verlangt
    passt: bool           # die exakte Seite stimmt mit der Seite der Krümmung überein
    kurve: tuple          # ((N, N·(E − x*)), …) auf KURVE_N


def analyse_vorzeichen(settings: Settings) -> Vorzeichen:
    m = modell_von(settings)
    xs = M.fixpunkt(m)
    mittel = M.mittelwert(m, settings.n)
    f1, f2, g = M.ableitungen(m)
    c = Nh.c_allgemein(m)
    luecke = mittel - xs
    seite = seite_von(luecke)
    c_seite = "unter" if c < 0 else "über"
    kurve = tuple((n, n * (M.mittelwert(m, n) - xs)) for n in C.KURVE_N)
    return Vorzeichen(m, settings.n, xs, mittel, luecke, seite, f1, f2, g, c, c_seite, seite == c_seite, kurve)


def modell_text(m: M.Modell) -> str:
    return {"sis": f"SIS mit R0 = {r0_text(m.parameter)}", "konvex": f"konvexe Drift mit κ = {zahl(m.parameter, 0)}", "kubisch": f"kubische Drift mit κ = {zahl(m.parameter, 0)}"}[m.art]


def verdict_vorzeichen(V: Vorzeichen) -> tuple[str, str]:
    """Verdikt Experiment 3: die Seite kommt aus der exakten Rechnung; die Krümmung wird nur als Erklärung genannt, wenn beide übereinstimmen."""
    wahrheit = "stationäre Verteilung ohne Absorption" if not V.modell.absorbierend else "quasistationäre Verteilung, bedingt auf Überleben"
    if V.seite == "genau auf":
        kern = f"Im Modell „{modell_text(V.modell)}“ liegt der Mittelwert bei N = {V.n} ({wahrheit}) genau auf x* (Abstand unter {sci(C.VORZEICHEN_TOL, 0)})."
        return "info", kern + f" Die Krümmung F″(x*) = {zahl(V.f2)} verlangt für großes N die Seite „{V.c_seite}“ (c = {zahl(V.c, 3)}); bei diesem N hebt sich beides auf."
    kern = f"Im Modell „{modell_text(V.modell)}“ liegt der Mittelwert bei N = {V.n} ({wahrheit}) {V.seite} x* (Lücke {zahl(V.luecke, 4)})."
    if V.passt:
        return "success", kern + f" Das passt zur Krümmung F″(x*) = {zahl(V.f2)}: für großes N verlangt c = F″·G/(4F′²) = {zahl(V.c, 3)} die Seite „{V.c_seite}“."
    return "warning", (kern + f" Die Krümmung F″(x*) = {zahl(V.f2)} würde für großes N die Seite „{V.c_seite}“ verlangen (c = {zahl(V.c, 3)}); bei diesem kleinen N gilt "
                       "die Formel nicht, die exakte Rechnung entscheidet.")


# ---- Experiment 4: was kostet es, die Lücke zu sehen? -------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Kosten:
    sim: S.SimErgebnis
    xs: float
    a1: float
    a2: float
    exakt: float
    z0: float            # (Simulation − x*)/SE
    z1: float            # (Simulation − a1)/SE
    zex: float           # (Simulation − exakt)/SE
    s0: float            # Lauf-Schritte für z = 3 an der Lücke Gleichung ↔ exakt
    s1: float
    s2: float
    aufgeloest0: bool
    aufgeloest1: bool


def schritte_je_lauf(tausend: int, laeufe: int) -> int:
    """Schritte je Lauf, damit die Lauf-Schritte insgesamt (Summe über alle Läufe) `tausend`·1000 nicht überschreiten."""
    return (tausend * 1000) // laeufe


def analyse_kosten(settings: Settings) -> Kosten:
    r0 = float(settings.sim_r0)
    sim = S.simuliere(settings.sim_n, r0, settings.sim_laeufe, schritte_je_lauf(settings.sim_tausend, settings.sim_laeufe), settings.sim_seed)
    exakt = M.mittelwert(M.sis(r0), settings.sim_n)
    xs, a1, a2 = Nh.naeherungen(r0, settings.sim_n)
    se = sim.se
    z0, z1, zex = ((sim.mittel - a) / se for a in (xs, a1, exakt)) if (se and math.isfinite(se) and se > 0) else (math.nan,) * 3
    s = [Ko.schritte_exakt(r0, settings.sim_n, exakt, o) for o in (0, 1, 2)]
    return Kosten(sim, xs, a1, a2, exakt, z0, z1, zex, s[0], s[1], s[2], abs(z0) >= C.Z_AUFGELOEST, abs(z1) >= C.Z_AUFGELOEST)


def verdict_kosten(K: Kosten) -> tuple[str, str]:
    """Verdikt Experiment 4: wie viele Standardfehler sieht die Simulation zwischen sich und x* bzw. a1; wie viele Lauf-Schritte brauchte z = 3 an der 1. Ordnung."""
    sim = K.sim
    if not math.isfinite(K.z0):
        return "warning", (f"Nach {gross(sim.lauf_schritte)} Lauf-Schritten insgesamt gibt es keinen Standardfehler: nur {sim.auswertbar} von {sim.laeufe} Läufen haben mindestens eine Messung "
                           "(die Läufe sind zu kurz oder ausgestorben). Mehr Lauf-Schritte oder weniger Läufe wählen.")
    seite = "unter" if K.z0 < 0 else "über"
    gl = "aufgelöst" if K.aufgeloest0 else "nicht aufgelöst"
    e1 = "aufgelöst" if K.aufgeloest1 else "nicht aufgelöst"
    text = (f"Nach {gross(sim.lauf_schritte)} Lauf-Schritten insgesamt ({sim.laeufe} Läufe × {sim.schritte_je_lauf} Schritte, N = {sim.n}, R0 = {r0_text(sim.r0)}) liegt die Simulation "
            f"{zahl(abs(K.z0), 1)} Standardfehler {seite} x* (Gleichung {gl}) und {zahl(abs(K.z1), 1)} Standardfehler von x* + c/N entfernt (1. Ordnung {e1}). "
            f"Für z = 3 an der 1. Ordnung wären rund {gross(K.s1)} Lauf-Schritte nötig (an der Gleichung rund {gross(K.s0)}, an der 2. Ordnung rund {gross(K.s2)}).")
    return ("success" if K.aufgeloest0 else "info"), text
