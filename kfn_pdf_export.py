"""PDF-Export des aktuellen Ergebnisses (fpdf2). Kernschriften sind latin-1: Umlaute gehen, Sonderzeichen werden ersetzt."""

from __future__ import annotations

from fpdf import FPDF

import kfn_evaluation as ev

_REPLACE = {"→": "->", "–": "-", "—": "-", "−": "-", "≤": "<=", "≥": ">=", "·": "*", "×": "x", "„": '"', "“": '"', "²": "2", "³": "3", "⁻": "-", "⁰": "0", "¹": "1", "⁴": "4",
            "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "κ": "kappa", "λ": "lambda", "″": "''", "′": "'", "≈": "ca.", "√": "Wurzel", "…": "...", "ν": "nu"}


def _s(text) -> str:
    out = str(text).replace("**", "").replace("`", "")
    for old, new in _REPLACE.items():
        out = out.replace(old, new)
    return out.encode("latin-1", "replace").decode("latin-1")


def _absatz(pdf: FPDF, titel: str, text: str) -> None:
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, _s(titel), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 4.8, _s(text), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def build_pdf(settings: ev.Settings, luecke: ev.Luecke, gelost: ev.Gelost, vorzeichen: ev.Vorzeichen, kosten: ev.Kosten) -> bytes:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, _s("Die bessere Gleichung: 1/N-Korrektur"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 4.8, _s(f"R0 = {ev.r0_text(settings.r0)}, N = {settings.n}. Zeitstetiges SIS (erfundene Betriebe im Verbund), Mittelwert der noch laufenden Epidemien "
                              "(quasistationaer, bedingt auf Ueberleben). Alles simuliert oder exakt gerechnet, keine Aussage ueber reale Seuchen."), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    _absatz(pdf, "Experiment 1: Wie weit liegt die Gleichung daneben?", ev.verdict_luecke(luecke)[1])
    pdf.set_font("Helvetica", "B", 8.5)
    widths = (22, 34, 34, 28, 28, 28)
    for w, h in zip(widths, ("N", "E[x] - x*", "Lücke / x*", "k1", "k2", "N/N*")):
        pdf.cell(w, 6, _s(h), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 8.5)
    for z in gelost.zellen:
        zeile = (z.n, ev.zahl(z.luecke, 5), ev.prozent(z.rel), ev.zahl(z.k1) if z.lesbar else "nicht lesbar", ev.zahl(z.k2) if z.lesbar else "nicht lesbar", ev.zahl(z.r, 2))
        for w, v in zip(widths, zeile):
            pdf.cell(w, 5.2, _s(v), border=1)
        pdf.ln()
    pdf.ln(3)
    _absatz(pdf, "Experiment 2: Wie viel macht die Korrektur gut?", ev.verdict_gelost(gelost)[1] + " " + ev.zaehlzeile())
    _absatz(pdf, "Experiment 3: Das Vorzeichen", ev.verdict_vorzeichen(vorzeichen)[1])
    _absatz(pdf, "Experiment 4: Was kostet es, die Lücke zu sehen?", ev.verdict_kosten(kosten)[1] + f" Zufalls-Seed der Simulation: {settings.sim_seed}.")
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4, _s("Quelle: korrektur-endliches-n-demo, Sebastian Hanisch. k = 1 - |E - a|/|E - x*| ist der gelöste Anteil der Lücke (k < 0: schlechter als die Gleichung)."),
                   new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
