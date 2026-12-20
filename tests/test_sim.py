"""Zufallsquelle und Simulation: Bitgleichheit mit der Kopie der Vorlage, Determinismus, Zähleinheit, Worst-Case am Regler-Maximum (Timeout, keine Zeit-Assertion)."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import kfn_constants as C
import kfn_evaluation as ev
import kfn_sim as S
from kfn_rng import SplitMix64

ROOT = Path(__file__).resolve().parent.parent


def referenz_splitmix(seed, k):
    """SplitMix64 von Hand mit Python-Ganzzahlen (unabhängig von kfn_rng): die ersten k Ausgaben."""
    mask = (1 << 64) - 1
    state = seed & mask
    aus = []
    for _ in range(k):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        aus.append(z ^ (z >> 31))
    return aus


def test_splitmix_kopie_gegen_bekannte_folge():
    """Die ersten Ausgaben zum Zufalls-Seed 0 (veröffentlichte Referenz des Verfahrens): 0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F."""
    g = SplitMix64(0)
    assert [g.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


@pytest.mark.parametrize("seed", [0, 1, 4711, 2**63 + 5])
def test_kopie_und_handrechnung_stimmen_ueberein(seed):
    g = SplitMix64(seed)
    assert [g.next_u64() for _ in range(20)] == referenz_splitmix(seed, 20)


@pytest.mark.parametrize("seed", [0, 1, 4711, 999999])
def test_vektorisierte_quelle_ist_bitgleich_zur_skalaren(seed):
    g = SplitMix64(seed)
    folge = np.array([g.random() for _ in range(300)])
    assert np.array_equal(folge, S.uniform(seed, np.arange(1, 301)))


def test_gleiche_eingabe_gleiche_simulation():
    a = S.simuliere(40, 2.0, 8, 3000, 5)
    b = S.simuliere(40, 2.0, 8, 3000, 5)
    assert a == b
    assert S.simuliere(40, 2.0, 8, 3000, 6).mittel != a.mittel


def test_blockgroesse_aendert_das_ergebnis_nicht():
    a = S.simuliere(40, 2.0, 8, 3000, 5, block=2048)
    b = S.simuliere(40, 2.0, 8, 3000, 5, block=97)
    assert a == b


def test_lauf_schritte_sind_die_summe_ueber_alle_laeufe():
    sim = S.simuliere(40, 2.0, 8, 3000, 5)
    assert sim.lauf_schritte == 8 * 3000 and sim.schritte_je_lauf == 3000 and sim.laeufe == 8


def test_gleiche_folge_in_zwei_prozessen_mit_verschiedenem_hash_seed():
    """Kein Einfluss der Hash-Randomisierung: dieselbe Simulation in zwei Prozessen (PYTHONHASHSEED 1 und 2) liefert dieselbe Prüfsumme."""
    ausgaben = []
    for hashseed in ("1", "2"):
        res = subprocess.run([sys.executable, str(ROOT / "tests" / "_probe.py"), str(ROOT), "hash"], capture_output=True, text=True,
                             env={**os.environ, "PYTHONHASHSEED": hashseed}, timeout=120)
        assert res.returncode == 0, res.stderr
        ausgaben.append(hashlib.sha256(res.stdout.encode()).hexdigest())
    assert ausgaben[0] == ausgaben[1]


def test_worst_case_am_regler_maximum_laeuft_durch():
    """Größtes N, größtes R0, größte Lauf-Schrittzahl, kleinste Läufezahl: das Maximum der Live-Regel (8·10⁶ Lauf-Schritte). Geprüft wird nicht die Zeit, sondern dass der Lauf
    im eigenen Prozess innerhalb eines großzügigen Timeouts endet und gültige Zahlen liefert."""
    res = subprocess.run([sys.executable, str(ROOT / "tests" / "_probe.py"), str(ROOT), "worst"], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    lauf_schritte, mittel, z0 = res.stdout.split()
    assert int(lauf_schritte) <= C.SIM_TAUSEND_MAX * 1000 and np.isfinite(float(mittel)) and np.isfinite(float(z0))


def test_kuerzester_lauf_am_minimum_hat_noch_messungen():
    """Kleinste Lauf-Schrittzahl bei größter Läufezahl und größtem N, R0 = 3: die Läufe sind länger als Einschwingzeit plus Messabstand (die Regler-Grenzen sind so gewählt)."""
    s = ev.Settings(sim_n=C.SIM_N_MAX, sim_r0=C.SIM_R0_MAX, sim_tausend=C.SIM_TAUSEND_MIN, sim_laeufe=C.SIM_LAEUFE_MAX)
    einschwing, abstand = S.mess_plan(s.sim_n, float(s.sim_r0))
    assert ev.schritte_je_lauf(s.sim_tausend, s.sim_laeufe) > einschwing + abstand
    k = ev.analyse_kosten(s)
    assert k.sim.auswertbar == s.sim_laeufe and np.isfinite(k.z0)
