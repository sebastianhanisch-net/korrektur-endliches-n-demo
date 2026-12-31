"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; jede Zahl der Hilfetexte wird belegt; je Preset die erwartete Verdikt-Zeile."""

import re

import pytest

import kfn_constants as C
import kfn_evaluation as ev
import kfn_naeherung as Nh
import kfn_presets as P

ERSTES = next(iter(C.PRESETS))


def settings(name):
    p = C.PRESETS[name]
    return ev.Settings(r0=p["r0"], n=p["n"], modell=p["modell"], sim_n=p["sim_n"], sim_r0=p["sim_r0"], sim_tausend=p["sim_tausend"], sim_laeufe=p["sim_laeufe"], sim_seed=p["sim_seed"])


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for preset in C.PRESETS.values():
        assert C.R0_MIN <= preset["r0"] <= C.R0_MAX and C.N_MIN <= preset["n"] <= C.N_MAX and C.MODELL_MIN <= preset["modell"] <= C.MODELL_MAX
        assert C.SIM_N_MIN <= preset["sim_n"] <= C.SIM_N_MAX and preset["sim_r0"] in (C.SIM_R0_MIN, C.SIM_R0_MAX)
        assert C.SIM_TAUSEND_MIN <= preset["sim_tausend"] <= C.SIM_TAUSEND_MAX and C.SIM_LAEUFE_MIN <= preset["sim_laeufe"] <= C.SIM_LAEUFE_MAX
        assert 0 <= preset["sim_seed"] <= C.SEED_MAX


def test_default_preset_equals_the_default_settings():
    assert settings(ERSTES) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_jedes_preset_hat_eine_eigene_einstellung():
    assert len({tuple(p.values()) for p in C.PRESETS.values()}) == len(C.PRESETS)


def test_lauf_schritte_am_maximum_bleiben_unter_der_live_regel():
    """Größte Lauf-Schrittzahl bei kleinster Läufezahl: ganzzahlige Division, die Summe überschreitet 8·10⁶ nie."""
    for tausend in (C.SIM_TAUSEND_MIN, C.DEFAULT_SIM_TAUSEND, C.SIM_TAUSEND_MAX):
        for laeufe in (C.SIM_LAEUFE_MIN, C.DEFAULT_SIM_LAEUFE, C.SIM_LAEUFE_MAX):
            assert ev.schritte_je_lauf(tausend, laeufe) * laeufe <= tausend * 1000


# ---- jede Zahl der Hilfetexte ist belegt -------------------------------------------------------------------------------------------------------
def test_hilfetexte_zahlen_stimmen_mit_der_rechnung():
    z = ev.zelle
    assert round(abs(z(80, 2.0).luecke), 3) == 0.014 and round(100 * z(80, 2.0).rel, 1) == 2.7                 # Ausgangswerte: 1,4·10⁻², 2,7 %
    assert round(100 * z(20, 2.0).rel, 1) == 11.3                                                                # Gleichung daneben
    assert z(20, 1.5).k1 < 0 and 20 / Nh.n_stern(1.5) < 1.6                                                      # Korrektur schlechter, „kleiner als das 1,6-Fache von N*“
    assert round(100 * z(40, 3.0).rel, 1) == 2.0 and ev.ab_von(ev.reihe(3.0), ev.genuegt) == 20                  # Gleichung genügt
    assert round(100 * z(640, 10.0).rel, 2) == 0.02 and round(abs(Nh.c_koeff(10.0)) / 640, 4) == 0.0002         # Ohne Effekt: Korrektur c/N rund 0,0002
    assert round(100 * z(640, 1.1).rel, 1) == 16.2                                                               # Genügt nicht
    assert round(100 * z(40, 1.2).rel, 1) == 2.2 and z(40, 1.2).luecke > 0 and z(640, 1.2).luecke < 0           # Zufällig nahe: Vorzeichenwechsel
    assert z(2, 2.0).luecke > 0                                                                                  # Sehr kleines N: über x*
    zahlen = {w for t in C.PRESET_HELP.values() for w in re.findall(r"\d+(?:,\d+)?", t)}
    assert zahlen <= {"2", "80", "20", "11,3", "1,5", "1,6", "3", "40", "2,0", "10", "640", "0,02", "1,1", "16,2", "1,2", "2,2", "1,4", "10", "2,7", "4", "1", "0", "0,0002"}   # keine ungeprüfte Zahl


def test_kubische_drift_preset_liegt_ueber_x_stern_trotz_negativer_kruemmung():
    V = ev.analyse_vorzeichen(settings("Kubische Drift (N = 4)"))
    assert V.f2 < 0 and V.luecke > 0 and not V.passt


# ---- je Preset die erwartete Verdikt-Zeile (Art der drei Verdikte der Modell-Experimente) ---------------------------------------------------------
ERWARTET = {
    "Ausgangswerte (R0 = 2, N = 80)": ("success", "success", "success"),
    "Gleichung daneben (R0 = 2, N = 20)": ("warning", "success", "success"),
    "Korrektur schlechter (R0 = 1,5, N = 20)": ("warning", "warning", "success"),
    "Gleichung genügt (R0 = 3, N = 40)": ("success", "success", "success"),
    "Ohne Effekt (R0 = 10, N = 640)": ("success", "success", "success"),
    "Genügt nicht (R0 = 1,1, N = 640)": ("warning", "success", "success"),
    "Zufällig nahe (R0 = 1,2, N = 40)": ("info", "info", "warning"),
    "Sehr kleines N (R0 = 2, N = 2)": ("warning", "warning", "warning"),
    "Kubische Drift (N = 4)": ("warning", "warning", "warning"),
}


def test_erwartungen_decken_alle_presets():
    assert set(ERWARTET) == set(C.PRESETS)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_verdikt_arten_je_preset(name):
    s = settings(name)
    arten = (ev.verdict_luecke(ev.analyse_luecke(s))[0], ev.verdict_gelost(ev.analyse_gelost(s))[0], ev.verdict_vorzeichen(ev.analyse_vorzeichen(s))[0])
    assert arten == ERWARTET[name]


def test_verdikt_texte_nennen_die_qsd_bedingung():
    """Jedes Verdikt der exakten Rechnung nennt „bedingt auf Überleben“ (Vorbedingung der QSD-Aussage), außer bei den Kontrollmodellen ohne Absorption."""
    for name in C.PRESETS:
        s = settings(name)
        assert "bedingt auf Überleben" in ev.verdict_luecke(ev.analyse_luecke(s))[1]
        assert "bedingt auf Überleben" in ev.verdict_vorzeichen(ev.analyse_vorzeichen(s))[1]
    assert "ohne Absorption" in ev.verdict_vorzeichen(ev.analyse_vorzeichen(ev.Settings(modell=1)))[1]
