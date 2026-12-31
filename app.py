"""Die bessere Gleichung: 1/N-Korrektur - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Die Gleichung für den Mittelwert („Mittelfeld“) liegt bei endlich vielen Betrieben im Verbund neben dem wahren Mittelwert der noch laufenden Epidemien. Die Demo
zeigt, wie weit, auf welcher Seite, was eine Korrektur der Ordnung 1/N davon gutmacht (und wann sie es schlechter macht) und was es kostet, die Lücke zu simulieren.

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

import kfn_constants as C
import kfn_evaluation as ev
from kfn_layout import dunkles_design, kopf_css
from kfn_pdf_export import build_pdf
from kfn_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from kfn_visualization import build_kosten, build_qsd, build_reihe, build_vorzeichen

st.set_page_config(page_title="Die bessere Gleichung – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=64)
def _luecke(r0, n):
    return ev.analyse_luecke(ev.Settings(r0=r0, n=n))


@st.cache_data(show_spinner=False, max_entries=64)
def _gelost(r0, n):
    return ev.analyse_gelost(ev.Settings(r0=r0, n=n))


@st.cache_data(show_spinner=False, max_entries=64)
def _vorzeichen(modell, r0, n):
    return ev.analyse_vorzeichen(ev.Settings(r0=r0, n=n, modell=modell))


@st.cache_data(show_spinner=False, max_entries=32)
def _kosten(sim_n, sim_r0, sim_tausend, sim_laeufe, sim_seed):
    return ev.analyse_kosten(ev.Settings(sim_n=sim_n, sim_r0=sim_r0, sim_tausend=sim_tausend, sim_laeufe=sim_laeufe, sim_seed=sim_seed))


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in kfn_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("📈 Die bessere Gleichung: 1/N-Korrektur")
st.markdown(
    """
Das **Mittelfeld** ist eine **Gleichung für den Mittelwert**: eine einzige Kurve für den Anteil der Befallenen, ohne Zufall, gerechnet so, als gäbe es unendlich viele Betriebe im Verbund
(hier: dx/dt = R0·x·(1 − x) − x, im Gleichgewicht x* = 1 − 1/R0). Bei **N Betrieben** liegt der wahre **Mittelwert der noch laufenden Epidemien** daneben, bei großem N ungefähr um **c/N**.
Die Demo zeigt, **wie weit** die Gleichung danebenliegt und auf **welcher Seite**, **wie viel eine Korrektur der Ordnung 1/N davon gutmacht**, wann sie es **schlechter** macht,
und **was es kostet**, die Lücke in einer Simulation zu sehen. Vehikel sind N erfundene Betriebe im Verbund (befallen oder gesund); es ist keine Aussage über reale Seuchen.

Weiter unten: die **❓ Kernfrage**, drei weitere **🔬 Experimente**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert die 1/N-Korrektur", expanded=True):
    st.markdown(
        """
1. **Die Gleichung** sagt, wo sich der Anteil der Befallenen einpendelt: bei x* = 1 − 1/R0. Sie kennt keinen Zufall und keine endliche Größe.
2. **Die Wahrheit** ist hier exakt gerechnet: die **quasistationäre Verteilung**, also die Verteilung des Anteils **unter der Bedingung, dass die Epidemie noch läuft** (bei endlichem N stirbt die
   Epidemie irgendwann aus, bei kleinem N schnell; das Aussterben erfasst keine Korrektur). Ihr Mittelwert E[x] liegt bei großem N unter x*, in führender Ordnung um **c/N** mit c = −1/(R0 − 1).
3. **Die Korrektur** ist x* + c/N (1. Ordnung) bzw. x* + c/N + d/N² (2. Ordnung). **k** misst, wie viel der Lücke sie gutmacht: k = 1 − |E − Näherung| / |E − x*|;
   **k < 0** heißt: schlechter als die Gleichung allein.
"""
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🌐 Verbund")
    r0 = st.slider("Ansteckung R0", *bounds("r0_slider"), key="r0_slider", step=0.1, format="%.1f",
                   help="Befall je befallenem Betrieb, bezogen auf die Genesung (Rate 1). Gilt für die Experimente 1, 2 und für das SIS in Experiment 3.")
    n = st.slider("Zahl der Betriebe N", *bounds("n_slider"), key="n_slider",
                  help="Größe des Verbunds. Experiment 2 zeigt immer das ganze N-Raster bis 640 und markiert dieses N.")
    st.header("🧭 Vorzeichen (Experiment 3)")
    modell = st.selectbox("Modell", options=list(range(C.MODELL_MIN, C.MODELL_MAX + 1)), format_func=lambda i: C.MODELL_NAMEN[i], key="modell_select",
                          help="Das SIS mit dem R0 oben oder eines der Kontrollmodelle mit anderer Krümmung der Gleichung (kein Befall, nur Mathematik).")
    st.header("🎲 Simulation (Experiment 4)")
    sim_n = st.slider("N der Simulation", *bounds("sim_n_slider"), key="sim_n_slider", step=10, help="Zahl der Betriebe in der Simulation.")
    sim_r0 = st.selectbox("R0 der Simulation", options=list(range(C.SIM_R0_MIN, C.SIM_R0_MAX + 1)), key="sim_r0_select", help="Nur R0 = 2 und R0 = 3 sind für die Simulation gemessen.")
    sim_tausend = st.slider("Lauf-Schritte insgesamt (in Tausend)", *bounds("sim_tausend_slider"), key="sim_tausend_slider", step=10,
                            help="Summe der Schritte über alle Läufe; die Schritte je Lauf ergeben sich daraus. Obergrenze 8·10⁶ wegen der Rechenzeit.")
    sim_laeufe = st.slider("Zahl der Läufe", *bounds("sim_laeufe_slider"), key="sim_laeufe_slider", step=64, help="Unabhängige Läufe; aus ihnen kommt der Standardfehler.")
    sim_seed = st.number_input("Zufalls-Seed der Simulation", *bounds("sim_seed_input"), key="sim_seed_input", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

r0 = round(float(r0), 1)
sync_query_params({"r0_slider": r0, "n_slider": int(n), "modell_select": int(modell), "sim_n_slider": int(sim_n), "sim_r0_select": int(sim_r0),
                   "sim_tausend_slider": int(sim_tausend), "sim_laeufe_slider": int(sim_laeufe), "sim_seed_input": int(sim_seed)})

settings = ev.Settings(r0, int(n), int(modell), int(sim_n), int(sim_r0), int(sim_tausend), int(sim_laeufe), int(sim_seed))
L = _luecke(settings.r0, settings.n)

# --- Ergebnis und Kernfrage (Experiment 1) -------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Gleichung x*", ev.zahl(L.xs, 4), delta="Fixpunkt 1 − 1/R0", delta_color="off")
m2.metric("Mittelwert E[x] (exakt)", ev.zahl(L.mittel, 4), delta=f"{ev.zahl(L.luecke, 4)} gegen x*", delta_color="off")
m3.metric("Lücke zur Gleichung", ev.prozent(L.rel), delta="in % von x*", delta_color="off")
if L.lebensdauer is not None:
    m4.metric("Lebensdauer 1/λ1", f"{ev.dauer_text(L.lebensdauer)} Genesungszeiten", delta="Zeit bis zum Aussterben", delta_color="off")
else:
    m4.metric("Lebensdauer 1/λ1", "nicht angezeigt", delta="über 10⁸ Genesungszeiten", delta_color="off")
st.plotly_chart(build_qsd(L), width="stretch", key="qsd_chart")
st.caption(
    f"Balken: quasistationäre Verteilung des Anteils x = I/N bei N = {L.n}, R0 = {ev.r0_text(L.r0)} (bedingt auf Überleben). Rot: Gleichung x*, grün gestrichelt: 1. Ordnung x* + c/N, "
    "schwarz gepunktet: exakter Mittelwert. "
    + ("Die Lebensdauer ist die erwartete Zeit bis zum Aussterben ab dieser Verteilung."
       if L.lebensdauer is not None else
       "Die Lebensdauer ist über 10⁸ Genesungszeiten; der Eigenwert λ1 wird unterhalb von 10⁻⁸ nicht angezeigt (Konvention dieser Demo; die dichte Zerlegung hat dort einen absoluten Fehler von etwa 3·10⁻¹⁴), deshalb zeigt die App dann keine Zahl.")
)

if st.button("📄 PDF erstellen", key="pdf_make"):
    st.session_state["pdf_bytes"] = (settings, build_pdf(settings, L, _gelost(settings.r0, settings.n), _vorzeichen(settings.modell, settings.r0, settings.n),
                                                         _kosten(settings.sim_n, settings.sim_r0, settings.sim_tausend, settings.sim_laeufe, settings.sim_seed)))
pdf_state = st.session_state.get("pdf_bytes")
if pdf_state is not None and pdf_state[0] == settings:
    st.download_button("⬇️ PDF herunterladen", data=pdf_state[1], file_name="korrektur-endliches-n.pdf", mime="application/pdf", key="pdf_download")

st.markdown("## ❓ Kernfrage (Experiment 1): Wie weit liegt die Gleichung beim Mittelwert daneben?")
kind, text = ev.verdict_luecke(L)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Wie viel macht die Korrektur gut?")
st.caption(
    "Für das R0 aus der Seitenleiste: der Betrag des Fehlers von Gleichung, 1. und 2. Ordnung gegen N auf dem festen N-Raster (4, 6, 10, 15, …, 640), beide Achsen logarithmisch. "
    "Gestrichelt: N* = R0(R0+1)/(R0−1)² und 2·N*. Ein Fehler von genau 0 wird als 10⁻¹⁶ gezeichnet."
)
G = _gelost(settings.r0, settings.n)
st.plotly_chart(build_reihe(G), width="stretch", key="reihe_chart")
tabelle = [{"N": z.n, "N/N*": ev.zahl(z.r, 2), "E[x] − x*": ev.zahl(z.luecke, 5), "Lücke in % von x*": ev.prozent(z.rel),
            "k1 (1. Ordnung)": ev.zahl(z.k1) if z.lesbar else "nicht lesbar", "k2 (2. Ordnung)": ev.zahl(z.k2) if z.lesbar else "nicht lesbar"} for z in G.zellen]
st.dataframe(tabelle, hide_index=True, width="stretch", height=min(35 * (len(tabelle) + 1) + 3, 420))
st.caption(
    "k ist nur lesbar, wenn die Lücke der Gleichung mindestens ein Zehntel der Verschiebung c/N ausmacht (Konvention dieser Demo); nahe einem Vorzeichenwechsel von E[x] − x* "
    "geht der Nenner gegen 0 und k explodiert. " + ev.zaehlzeile() + " (eingefroren, Raster bis N = 1280; Erzeuger `kfn_freeze.py`)"
)
kind, text = ev.verdict_gelost(G)
getattr(st, kind)(text)

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Auf welcher Seite liegt der Mittelwert?")
st.caption(
    "Das Vorzeichen der Lücke folgt für großes N der Krümmung der Gleichung, c = F″(x*)·G(x*)/(4·F′(x*)²), im SIS und bei der kubischen Drift aber nicht bei kleinem N. Hier SIS, eine konvexe und eine kubische Drift "
    "(Kontrollmodelle ohne Befall-Bedeutung). Die Wahrheit ist für SIS und die kubische Drift die quasistationäre Verteilung (bedingt auf Überleben), für die konvexe Drift die "
    "stationäre Verteilung ohne Absorption."
)
V = _vorzeichen(settings.modell, settings.r0, settings.n)
v1, v2, v3 = st.columns(3)
v1.metric("F″(x*)", ev.zahl(V.f2), delta="Krümmung der Gleichung", delta_color="off")
v2.metric("c = F″·G/(4F′²)", ev.zahl(V.c, 4), delta="Leitordnung für großes N", delta_color="off")
v3.metric(f"N·(E − x*) bei N = {V.n}", ev.zahl(V.n * V.luecke, 4), delta=f"exakt, Seite: {V.seite} x*", delta_color="off")
st.plotly_chart(build_vorzeichen(V), width="stretch", key="vorzeichen_chart")
kind, text = ev.verdict_vorzeichen(V)
getattr(st, kind)(text)
st.caption(
    "**Falle:** „Die Simulation liegt über der Gleichung“ ist kein Gesetz. Im SIS liegt der Mittelwert bei großem N darunter; wer das umkehrt, liest ein Ergebnis aus einem anderen Modell "
    "(etwa einem Supermarkt mit Warteschlangen, dessen Simulation über dem Grenzwert liegt) in dieses hinein. **Negativbefund:** dass die Einseitigkeit dort aus derselben Krümmung folgt, "
    "ist in dieser Demo nicht gezeigt."
)

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Was kostet es, die Lücke zu sehen?")
st.caption(
    f"Simulation mit der gleichmäßigten Kette (SplitMix64, ein Zufallswert je Schritt und Lauf, Start bei round(N·x*), die ersten {ev.zahl(C.EINSCHWING_ZEIT, 0)} Zeiteinheiten ungemessen, "
    f"dann alle {ev.zahl(C.MESS_ABSTAND_ZEIT, 1)} Zeiteinheiten). Gezählt wird in **Lauf-Schritten insgesamt**, der Summe über alle Läufe. Ein Zufalls-Seed: andere Seeds ergeben andere z-Werte."
)
K = _kosten(settings.sim_n, settings.sim_r0, settings.sim_tausend, settings.sim_laeufe, settings.sim_seed)
k1c, k2c, k3c = st.columns(3)
k1c.metric("Lauf-Schritte insgesamt", ev.gross(K.sim.lauf_schritte), delta=f"{K.sim.laeufe} Läufe × {K.sim.schritte_je_lauf} Schritte", delta_color="off")
k2c.metric("Simulation ± Standardfehler", f"{ev.zahl(K.sim.mittel, 5)} ± {ev.zahl(K.sim.se, 5)}" if K.sim.auswertbar > 1 else "–", delta=f"exakt {ev.zahl(K.exakt, 5)}", delta_color="off")
k3c.metric("Abstand zu x*", f"{ev.zahl(K.z0, 1)} SE" if K.sim.auswertbar > 1 else "–", delta=f"zu x* + c/N: {ev.zahl(K.z1, 1)} SE" if K.sim.auswertbar > 1 else "", delta_color="off")
st.plotly_chart(build_kosten(K), width="stretch", key="kosten_chart")
kind, text = ev.verdict_kosten(K)
getattr(st, kind)(text)
fz = ev.eingefroren()["gegenfall"]
st.caption(
    f"**Gegenfall (eingefroren, zu teuer für den Live-Lauf):** N = {fz['n']}, R0 = {ev.r0_text(fz['r0'])}, {fz['laeufe']} Läufe × {fz['schritte_je_lauf']} Schritte = {ev.gross(fz['lauf_schritte'])} "
    f"Lauf-Schritte, Zufalls-Seed {fz['seed']}: die Simulation liegt {ev.zahl(abs(fz['z_xs']), 1)} Standardfehler unter x* und {ev.zahl(abs(fz['z_a1']), 1)} Standardfehler von x* + c/N entfernt; "
    f"die 1. Ordnung ist dort {'aufgelöst' if abs(fz['z_a1']) >= C.Z_AUFGELOEST else 'nicht aufgelöst'} (nur dieser eine Zufalls-Seed; andere Seeds streuen, siehe README). "
    "Die Schrittzahlen im Verdikt rechnen mit der Führungsordnung der Varianz (bei kleinem N ungenauer; die Zahl ist ein Richtwert, keine Garantie)."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
fe = ev.eingefroren()
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wo die Demo es zeigt |
|---|---|---|
| **Gut durchmischt, eine Dimension** (SIS mit Sprüngen ±1, Raten N·b(x) und N·d(x)) | Die Formel c = F″G/(4F′²) gilt nur für diese Bauart; Netze, Räume und mehrere Gruppen sind hier nicht gerechnet. Der Supermarkt (Warteschlangen mit Wahl von d Spuren) ist **nicht** gezeigt. | – |
| **Mittelwert bedingt auf Überleben** (quasistationär) | Ein Mittel über alle Läufe mit den Ausgestorbenen als 0 sinkt mit der Zeit; die Korrektur erfasst das Aussterben nicht, und auch der Mittelwert der Überlebenden liegt daneben (um die Lücke dieser Demo). | Experiment 1 |
| **Exponentielle Genesung, Rate 1** | Andere Genesungsverteilungen sind nicht untersucht. | – |
| **N groß genug** | Die Korrektur c/N ist eine Leitordnung für N → ∞. Auf dem festen Raster aus 7 Werten von R0 und 17 Werten von N macht sie es in {fe['zaehlungen']['119']['k1_neg']} von 119 Zellen schlechter als die Gleichung (davon 5, in denen E fast genau auf x* liegt und k nicht lesbar ist), auf allen ganzen N dieser sieben R0 bei N/N* bis {ev.zahl(fe['fein']['k1_neg_max_r'], 2)}. | Experiment 2 |
| **Mehr Terme sind besser** | Die 2. Ordnung ist in {fe['zaehlungen']['119']['k2_neg']} von 119 Zellen schlechter als die Gleichung und braucht nach der Führungsordnung ∝ N⁶ Lauf-Schritte (aus der Formel, nicht simuliert; Experiment 4). | – |
| **Das Vorzeichen folgt der Krümmung** | Im SIS und bei der kubischen Drift nur für großes N: bei kleinem N liegt der Mittelwert umgekehrt (im SIS bei R0 = 1,5 bis N = 11, bei der kubischen Drift bis N = 5). Bei der konvexen Drift folgt er der Krümmung bei jedem getesteten N von 2 bis 300 (zwei Modelle, κ = 1 und 3). | Experiment 3 |
| **Gemessener Bereich** | R0 von 1,1 bis 10, N bis 1280, nur das SIS mit zwei Kontrollmodellen; R0 nahe 1 und nicht exponentielle Genesung nicht; ein Zufalls-Seed je Simulation. | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind $N$ Betriebe, von denen $I$ befallen sind, und die Raten: Befall mit $b_I = R_0\, I (N-I)/N$, Genesung mit $d_I = I$; $I = 0$ ist absorbierend.
Gesucht ist der Mittelwert des Anteils $x = I/N$ **unter der Bedingung, dass die Epidemie noch läuft**, und wie weit die Gleichung davon abweicht.

| Symbol | Bedeutung |
|---|---|
| $N$, $I$, $x = I/N$ | Zahl der Betriebe, Zahl der befallenen, Anteil der befallenen |
| $R_0$ | Befall je befallenem Betrieb im Verhältnis zur Genesung (Rate 1) |
| $F(x)$ | Drift der Gleichung: $F(x) = R_0 x (1-x) - x$; die Gleichung ist $\dot x = F(x)$ |
| $x^*$ | stabiler Fixpunkt der Gleichung: $x^* = 1 - 1/R_0$ |
| $\nu$, $\lambda_1$ | quasistationäre Verteilung auf $I = 1, \dots, N$ und kleinster Eigenwert (Aussterberate) |
| $E[x]$ | Mittelwert des Anteils unter $\nu$ |
| $c$, $d$, $N^*$ | $c = -1/(R_0-1)$, $d = -R_0(R_0+1)/(R_0-1)^3$, $N^* = d/c = R_0(R_0+1)/(R_0-1)^2$ |
| $a_0, a_1, a_2$ | $x^*$, $x^* + c/N$, $x^* + c/N + d/N^2$ |
| $k_j$ | gelöster Anteil der Lücke: $k_j = 1 - \lvert E[x] - a_j\rvert / \lvert E[x] - x^*\rvert$ |
| $G(x)$ | Summe von Befalls- und Genesungsrate je Betrieb: $G = R_0 x(1-x) + x$ |

**Wahrheit.** $\nu$ ist der linke Eigenvektor von $-Q$ (Generator auf $I = 1..N$, Diagonale $b_I + d_I$, Nebendiagonalen $-b_I$ und $-d_I$) zum kleinsten Eigenwert $\lambda_1$.
Das ist exakt gerechnet (dichte Eigenzerlegung der mit $\sqrt{b_I d_{I+1}}$ symmetrisierten Matrix), nichts gewürfelt. Unterhalb von $\lambda_1 = 10^{-8}$ zeigt die App $\lambda_1$ nicht mehr an (Konvention; die dichte Zerlegung hat einen absoluten Fehler von etwa $3\cdot 10^{-14}$, unterhalb von etwa $10^{-13}$ ist sie Rauschen).

**Herleitung der Korrektur.** Für eine Funktion $g$ gilt $E_\nu[Lg] = -\lambda_1 E_\nu[g]$ ($L$ der Generator). Mit $g = x$ folgt $E[F] = -\lambda_1 E[x]$; mit $g = y^2$, $y = x - x^*$, folgt
$E[2yF + G/N] - \nu_1 x^{*2} = -\lambda_1 E[y^2]$ (der Randterm kommt vom Sprung nach 0). Entwickelt man $F$ um $x^*$ ($F' = 1 - R_0$, $F'' = -2R_0$), ergibt sich
$$E[x] - x^* = \frac{F''(x^*)\, G(x^*)}{4\, F'(x^*)^2}\cdot\frac1N + O(N^{-2}) = -\frac{1}{R_0 - 1}\cdot\frac1N + O(N^{-2}).$$
**Voraussetzungen:** eine Dimension, Raten $N b(x)$ und $N d(x)$ genau, stabiler Fixpunkt; es ist die Leitordnung für $N \to \infty$ und gilt bei kleinem $N$ nicht.

**Kosten der Beobachtung.** Nahe $x^*$ ist $x$ ein Ornstein-Uhlenbeck-Prozess mit Varianz $V = 1/(R_0 N)$ und Zeitkonstante $\tau = 1/(R_0-1)$. Das Zeitmittel über die Zeit $T$ hat die Varianz $2V\tau/T$;
die gleichmäßigte Kette macht $\Lambda = N(R_0+1)^2/(4R_0)$ Schritte je Zeiteinheit. Eine Lücke $g$ wird mit $z$ Standardfehlern gesehen bei
$$\text{Lauf-Schritte insgesamt} = \frac{z^2 \cdot 2 V \tau \Lambda}{g^2}.$$

**Handbeispiel.** $N = 2$, $R_0 = 2$: Zustände 1 und 2, Raten $b_1 = 1$, $d_1 = 1$, $d_2 = 2$. $\lambda_1$ löst $\lambda^2 - 4\lambda + 2 = 0$, also $\lambda_1 = 2 - \sqrt 2$; die QSD ist
$\nu_2/\nu_1 = 1/\sqrt 2$, und $E[x] = (\tfrac12 + \tfrac{1}{\sqrt 2})/(1 + \tfrac{1}{\sqrt 2}) = \sqrt 2 / 2 \approx 0{,}707$, **über** $x^* = 0{,}5$: bei sehr kleinem $N$ liegt der Mittelwert auf der anderen Seite.

**Literatur.** N. Gast, B. Van Houdt: [*A Refined Mean Field Approximation*](https://inria.hal.science/hal-01622054), Proceedings of the ACM on Measurement and Analysis of Computing Systems 1(2), Artikel 33 (2017).
Ihr Satz 3.1 gibt den Vorfaktor von $1/N$ aus Ableitungen der Drift und einer Lyapunov-Gleichung an; in einer Dimension und ohne $N$-abhängige Drift ergibt das die Formel für $c$ oben.
**Das SIS deckt der Satz aber nicht ab:** er verlangt einen einzigen Ruhepunkt, auf den alle Anfangswerte exponentiell zulaufen (das SIS hat daneben $x = 0$), und spricht über die stationäre Verteilung (beim SIS liegt sie ganz auf 0), nicht über die quasistationäre.
Dass $c$ hier für großes $N$ trotzdem passt, ist an der exakten Verteilung gerechnet, nicht aus dem Satz abgeleitet. Die Momentenrechnung dieser Demo ist eine eigene Rechnung.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
