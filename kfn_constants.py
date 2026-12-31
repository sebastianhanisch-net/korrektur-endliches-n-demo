"""Konstanten: Regler-Grenzen, feste Annahmen, Raster, Schwellen, Farben und Presets.

Rechenaufwand am Regler-Maximum (Live-Regel: höchstens 10 s je Klick auf Streamlit Cloud; gerechnet wird lokal, der Cloud-Faktor 3 bis 5 ist eine Annahme):
* Exakte Rechnung: dichte Eigenzerlegung der Größe N, O(N³): N = 640 rund 0,13 s, die 15 Rasterwerte bis 640 zusammen rund 0,22 s (lokale Messung).
* Simulation: höchstens 8·10⁶ Lauf-Schritte insgesamt (SIM_TAUSEND_MAX), gleichmäßigte Kette, ein SplitMix64-Wert je Schritt und Lauf.
"""

# ---- Regler (Grenzen stehen nur hier; die App liest sie aus kfn_presets.bounds()) -----------------------------------------------------------
R0_MIN, R0_MAX, DEFAULT_R0 = 1.1, 10.0, 2.0
N_MIN, N_MAX, DEFAULT_N = 2, 640, 80
MODELL_MIN, MODELL_MAX, DEFAULT_MODELL = 0, 3, 0
MODELL_SIS, MODELL_KONVEX_1, MODELL_KONVEX_3, MODELL_KUBISCH = 0, 1, 2, 3
MODELL_NAMEN = {
    MODELL_SIS: "Betriebe im Verbund (SIS, Raten b = R0·I·(N−I)/N und d = I)",
    MODELL_KONVEX_1: "Konvexe Drift κ = 1 (Kontrollmodell)",
    MODELL_KONVEX_3: "Konvexe Drift κ = 3 (Kontrollmodell)",
    MODELL_KUBISCH: "Kubische Drift κ = 4 (Kontrollmodell)",
}
SIM_N_MIN, SIM_N_MAX, DEFAULT_SIM_N = 40, 320, 80
SIM_R0_MIN, SIM_R0_MAX, DEFAULT_SIM_R0 = 2, 3, 2           # nur diese beiden R0 sind für die Simulation gemessen
SIM_TAUSEND_MIN, SIM_TAUSEND_MAX, DEFAULT_SIM_TAUSEND = 4000, 8000, 5120   # Lauf-Schritte insgesamt, in Tausend
SIM_LAEUFE_MIN, SIM_LAEUFE_MAX, DEFAULT_SIM_LAEUFE = 256, 512, 256
SEED_MAX, DEFAULT_SIM_SEED = 999999, 4711

# ---- feste Annahmen --------------------------------------------------------------------------------------------------------------------------
GENESUNG = 1.0                       # Genesungsrate: die Zeit wird in Genesungsdauern gemessen
LAMBDA_LESBAR = 1e-8                 # kleinster Wert von λ1, den die App anzeigt (Konvention; die dichte Zerlegung hat einen absoluten Fehler von etwa 3e-14, unterhalb von etwa 1e-13 ist sie Rauschen)
LAMBDA_NEGATIV_TOL = 1e-10           # Test: λ1 > −LAMBDA_NEGATIV_TOL (löserabhängig; nicht „> 0“)
GENUEGT_SCHWELLE = 0.05              # „die Gleichung genügt“: Lücke höchstens 5 % von x*
NENNER_LESBAR = 0.1                  # k ist nur lesbar, wenn |E − x*| mindestens diesen Bruchteil von |a1 − x*| hat (Konvention dieser Demo)
VORZEICHEN_TOL = 1e-12               # |E − x*| darunter heißt „genau auf x*“
Z_AUFGELOEST = 3.0                   # eine Lücke gilt als aufgelöst, wenn die Simulation sie mit mindestens 3 Standardfehlern sieht
MESS_ABSTAND_ZEIT = 0.5              # Messung alle 0,5 Zeiteinheiten (Genesungsdauern)
EINSCHWING_ZEIT = 10.0               # die ersten 10 Zeiteinheiten werden nicht gemessen

# ---- Raster ----------------------------------------------------------------------------------------------------------------------------------
RASTER_R0 = (1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0)
RASTER_N = (4, 6, 10, 15, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640)   # live
RASTER_N_FROZEN = (960, 1280)                                                  # nur eingefroren (JSON)
RASTER_N17 = RASTER_N + RASTER_N_FROZEN
KURVE_N = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640)   # Experiment 3
FEIN_N_MAX, FEIN_N_MAX_R011 = 300, 420    # Feinraster aller ganzen N: bis 300, bei R0 = 1,1 bis 420
FROZEN_FILE = "kfn_eingefroren.json"

# ---- Farben ----------------------------------------------------------------------------------------------------------------------------------
COLOR_QSD = "#4c78a8"
COLOR_GLEICHUNG = "#c0392b"
COLOR_ERSTE = "#2F6B65"
COLOR_ZWEITE = "#8e6bbf"
COLOR_EXAKT = "#222222"
COLOR_SIM = "#e69f00"


def _preset(r0=DEFAULT_R0, n=DEFAULT_N, modell=DEFAULT_MODELL, sim_n=DEFAULT_SIM_N, sim_r0=DEFAULT_SIM_R0, sim_tausend=DEFAULT_SIM_TAUSEND,
            sim_laeufe=DEFAULT_SIM_LAEUFE, sim_seed=DEFAULT_SIM_SEED):
    """Ein Preset nennt jeden Regler ausdrücklich (Test in tests/test_presets.py)."""
    return {"r0": r0, "n": n, "modell": modell, "sim_n": sim_n, "sim_r0": sim_r0, "sim_tausend": sim_tausend, "sim_laeufe": sim_laeufe, "sim_seed": sim_seed}


PRESETS = {
    "Ausgangswerte (R0 = 2, N = 80)": _preset(),
    "Gleichung daneben (R0 = 2, N = 20)": _preset(n=20),
    "Korrektur schlechter (R0 = 1,5, N = 20)": _preset(r0=1.5, n=20),
    "Gleichung genügt (R0 = 3, N = 40)": _preset(r0=3.0, n=40),
    "Ohne Effekt (R0 = 10, N = 640)": _preset(r0=10.0, n=640),
    "Genügt nicht (R0 = 1,1, N = 640)": _preset(r0=1.1, n=640),
    "Zufällig nahe (R0 = 1,2, N = 40)": _preset(r0=1.2, n=40),
    "Sehr kleines N (R0 = 2, N = 2)": _preset(n=2),
    "Kubische Drift (N = 4)": _preset(n=4, modell=MODELL_KUBISCH),
}
PRESET_HELP = {
    "Ausgangswerte (R0 = 2, N = 80)": "R0 = 2, N = 80: die Gleichung liegt um 1,4·10⁻² (2,7 % von x*) neben dem Mittelwert der noch laufenden Epidemien; die Korrektur erster Ordnung holt davon einen großen Teil.",
    "Gleichung daneben (R0 = 2, N = 20)": "R0 = 2, N = 20: 11,3 % von x* Abstand, die Gleichung genügt hier nicht.",
    "Korrektur schlechter (R0 = 1,5, N = 20)": "R0 = 1,5, N = 20: die Korrektur macht es schlechter als die Gleichung (N ist kleiner als das 1,6-Fache von N*).",
    "Gleichung genügt (R0 = 3, N = 40)": "R0 = 3, N = 40: 2,0 % von x*, die Gleichung genügt (auf dem Raster dauerhaft ab N = 20).",
    "Ohne Effekt (R0 = 10, N = 640)": "R0 = 10, N = 640: 0,02 % von x*, die Lücke ist winzig; die Korrektur ändert den Wert nur um rund 0,0002.",
    "Genügt nicht (R0 = 1,1, N = 640)": "R0 = 1,1, N = 640: noch 16,2 % von x* Abstand; bei R0 nahe 1 braucht die Gleichung sehr große N.",
    "Zufällig nahe (R0 = 1,2, N = 40)": "R0 = 1,2, N = 40: nur 2,2 % von x*, aber zufällig: dort wechselt die Lücke ihr Vorzeichen.",
    "Sehr kleines N (R0 = 2, N = 2)": "N = 2: der Mittelwert liegt über x*, die Richtung der Lücke ist bei kleinem N umgekehrt.",
    "Kubische Drift (N = 4)": "Experiment 3 mit der kubischen Drift bei N = 4: die Krümmung F″ ist negativ, der Mittelwert liegt trotzdem nicht unter x*.",
}
