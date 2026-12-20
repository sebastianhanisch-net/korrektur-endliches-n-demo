"""Hilfsskript für tests/test_sim.py (läuft in einem eigenen Prozess): Argument 1 = Wurzelordner, Argument 2 = Modus.

* `hash`: eine kleine Simulation, gibt Mittel und Standardfehler aus (Vergleich zwischen Prozessen mit verschiedenem PYTHONHASHSEED).
* `worst`: das Maximum der Live-Regel (größtes N, größtes R0, größte Lauf-Schrittzahl, kleinste Läufezahl); gibt die Zahl der Lauf-Schritte aus. Der Aufrufer setzt ein Timeout."""

import sys

sys.path.insert(0, sys.argv[1])

import kfn_constants as C  # noqa: E402
import kfn_evaluation as ev  # noqa: E402
import kfn_sim as S  # noqa: E402

if sys.argv[2] == "hash":
    r = S.simuliere(40, 2.0, 8, 3000, 5)
    print(repr(r.mittel), repr(r.se))
else:
    k = ev.analyse_kosten(ev.Settings(sim_n=C.SIM_N_MAX, sim_r0=C.SIM_R0_MAX, sim_tausend=C.SIM_TAUSEND_MAX, sim_laeufe=C.SIM_LAEUFE_MIN))
    print(k.sim.lauf_schritte, repr(k.sim.mittel), repr(k.z0))
