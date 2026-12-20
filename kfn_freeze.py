"""Erzeuger der eingefrorenen Zahlen `kfn_eingefroren.json` (Raster bis N = 1280, Zählungen, Feinraster, Gegenfall der Simulation).

Warum eingefroren: N = 960 und 1280 brauchen live zu lange (dichte Eigenzerlegung, O(N³): N = 1280 rund 2 s lokal; Streamlit Cloud ist langsamer), und die Simulation
mit 1,9·10⁷ Lauf-Schritten liegt über der Live-Grenze von 8·10⁶. Alles andere der App rechnet live.

Aufruf (immer mit dem vollen Python-Pfad, Eingabe von /dev/null):
    python kfn_freeze.py            schreibt kfn_eingefroren.json
    python kfn_freeze.py --check    rechnet neu und vergleicht mit der Datei (Exit-Code 1 bei Abweichung)
"""

import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import kfn_constants as C
import kfn_evaluation as ev
import kfn_naeherung as Nh
import kfn_sim as S

GEGENFALL = {"n": 80, "r0": 2.0, "laeufe": 64, "schritte_je_lauf": 300_000, "seed": 13579}
ZIEL = Path(__file__).resolve().parent / C.FROZEN_FILE


def _zeile(z: ev.Zelle) -> dict:
    return {"n": z.n, "mittel": z.mittel, "luecke": z.luecke, "rel": z.rel, "lam": z.lam, "k1": z.k1, "k2": z.k2, "r": z.r}


def zaehle(zellen) -> dict:
    return {"E_ueber": sum(z.luecke > 0 for z in zellen), "E_unter": sum(z.luecke < 0 for z in zellen), "k1_pos": sum(z.k1 > 0 for z in zellen),
            "k1_neg": sum(z.k1 < 0 for z in zellen), "k2_besser": sum(z.k2 > z.k1 for z in zellen), "k2_neg": sum(z.k2 < 0 for z in zellen)}


@lru_cache(maxsize=1)
def raster17() -> dict:
    """7 R0 × 17 N (119 Zellen), je R0 die Liste der Zellen."""
    return {r0: ev.reihe(r0, C.RASTER_N17) for r0 in C.RASTER_R0}


def ab_werte(zs) -> dict:
    return {"unter": ev.ab_von(zs, lambda z: z.luecke < 0), "k50": ev.ab_von(zs, lambda z: z.k1 >= 0.5), "k90": ev.ab_von(zs, lambda z: z.k1 >= 0.9),
            "genuegt": ev.ab_von(zs, ev.genuegt)}


@lru_cache(maxsize=1)
def fein() -> dict:
    """Feinraster: alle ganzen N von 2 bis 300 (bei R0 = 1,1 bis 420), je R0 und zusammengefasst."""
    je = {}
    for r0 in C.RASTER_R0:
        bis = C.FEIN_N_MAX_R011 if r0 == 1.1 else C.FEIN_N_MAX
        zs = ev.reihe(r0, range(2, bis + 1))
        je[f"{r0:.1f}"] = {
            "n_max": bis,
            "letztes_n_mit_E_ge_xs": max((z.n for z in zs if z.luecke >= -C.VORZEICHEN_TOL), default=None),
            "k1_neg_max_r": max((z.r for z in zs if z.k1 < 0), default=0.0),
            "k50": ev.ab_von(zs, lambda z: z.k1 >= 0.5), "k90": ev.ab_von(zs, lambda z: z.k1 >= 0.9), "genuegt": ev.ab_von(zs, ev.genuegt),
            "k50_r": None, "k90_r": None,
        }
        n_s = Nh.n_stern(r0)
        for name in ("k50", "k90"):
            if je[f"{r0:.1f}"][name] is not None:
                je[f"{r0:.1f}"][name + "_r"] = je[f"{r0:.1f}"][name] / n_s
    return {"je_r0": je, "k1_neg_max_r": max(v["k1_neg_max_r"] for v in je.values())}


def gegenfall() -> dict:
    g = GEGENFALL
    sim = S.simuliere(g["n"], g["r0"], g["laeufe"], g["schritte_je_lauf"], g["seed"])
    z = ev.zelle(g["n"], g["r0"])
    xs, a1, _a2 = Nh.naeherungen(g["r0"], g["n"])
    return {**g, "lauf_schritte": sim.lauf_schritte, "mittel": sim.mittel, "se": sim.se, "exakt": z.mittel, "z_xs": (sim.mittel - xs) / sim.se,
            "z_a1": (sim.mittel - a1) / sim.se, "z_exakt": (sim.mittel - z.mittel) / sim.se, "lebend": sim.lebend}


def berechne() -> dict:
    r = raster17()
    alle = [z for zs in r.values() for z in zs]
    live = [z for z in alle if z.n <= C.RASTER_N[-1]]
    return {
        "version": 1,
        "hinweis": "Erzeugt von kfn_freeze.py; nicht von Hand ändern. N = 960 und 1280 sowie der Gegenfall der Simulation sind live zu teuer.",
        "r0": list(C.RASTER_R0), "n": list(C.RASTER_N17),
        "raster": {f"{r0:.1f}": [_zeile(z) for z in zs] for r0, zs in r.items()},
        "zaehlungen": {"119": zaehle(alle), "105": zaehle(live)},
        "k1_neg_max_r_raster": max(z.r for z in alle if z.k1 < 0),
        "ab": {f"{r0:.1f}": ab_werte(zs) for r0, zs in r.items()},
        "fein": {"k1_neg_max_r": fein()["k1_neg_max_r"], "je_r0": fein()["je_r0"]},
        "gegenfall": gegenfall(),
    }


def _vergleiche(a, b, pfad="") -> list[str]:
    """Strukturgleich und Zahlen auf 1e-9 relativ (plattformabhängiges letztes Bit der Eigenzerlegung)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{pfad}: Schlüssel {sorted(set(a) ^ set(b))}"]
        return [m for k in a for m in _vergleiche(a[k], b[k], f"{pfad}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{pfad}: Länge {len(a)} gegen {len(b)}"]
        return [m for i, (x, y) in enumerate(zip(a, b)) for m in _vergleiche(x, y, f"{pfad}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if isinstance(a, float) and isinstance(b, float) and (math.isnan(a) and math.isnan(b)):
            return []
        # λ1 unterhalb der Rauschgrenze (1e-10) ist Rauschen der Zerlegung und plattformabhängig: dort zählt nur die Größenordnung nicht
        if pfad.endswith("/lam") and abs(a) < 1e-8 and abs(b) < 1e-8:
            return []
        return [] if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-11) else [f"{pfad}: {a!r} gegen {b!r}"]
    return [] if a == b else [f"{pfad}: {a!r} gegen {b!r}"]


def pruefe(neu: dict | None = None) -> list[str]:
    """Differenzen zwischen der Datei und einer frischen Rechnung (leere Liste = in Ordnung)."""
    neu = neu if neu is not None else berechne()
    alt = json.loads(ZIEL.read_text(encoding="utf-8"))
    return _vergleiche(alt, json.loads(json.dumps(neu)))


def main(argv) -> int:
    if "--check" in argv:
        diff = pruefe()
        print("GESAMT: eingefrorene Zahlen stimmen" if not diff else "ABWEICHUNGEN:\n" + "\n".join(diff[:40]))
        return 1 if diff else 0
    ZIEL.write_text(json.dumps(berechne(), indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"geschrieben: {ZIEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
