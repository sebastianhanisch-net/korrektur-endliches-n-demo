"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import math

import plotly.graph_objects as go

import kfn_constants as C
import kfn_naeherung as Nh


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_qsd(L):
    """Quasistationäre Verteilung des Anteils x = I/N mit den Marken x* (Gleichung), x* + c/N (1. Ordnung) und dem exakten Mittelwert."""
    x = [float(i) / L.n for i in L.zustaende]
    fig = go.Figure(go.Bar(x=x, y=[float(p) for p in L.wahrsch], marker_color=C.COLOR_QSD, name="quasistationäre Verteilung", hovertemplate="x = %{x:.3f}: %{y:.4f}<extra></extra>"))
    for wert, farbe, name, dash in ((L.xs, C.COLOR_GLEICHUNG, "Gleichung x*", "solid"), (L.a1, C.COLOR_ERSTE, "1. Ordnung x* + c/N", "dash"), (L.mittel, C.COLOR_EXAKT, "exakter Mittelwert", "dot")):
        fig.add_trace(go.Scatter(x=[wert, wert], y=[0, max(float(p) for p in L.wahrsch)], mode="lines", line=dict(color=farbe, width=2.5, dash=dash), name=name,
                                 hovertemplate=f"{name} = {wert:.4f}<extra></extra>"))
    fig.update_xaxes(title_text="Anteil der Befallenen x = I/N", range=[0, 1])
    fig.update_yaxes(title_text="Wahrscheinlichkeit")
    return _base(fig)


def _pos(werte, boden=1e-16):
    return [max(abs(w), boden) for w in werte]


def _fehler(z):
    """Fehler der Gleichung, der 1. und der 2. Ordnung einer Zelle."""
    erste = z.xs + Nh.c_koeff(z.r0) / z.n
    return z.luecke, z.mittel - erste, z.mittel - (erste + Nh.d_koeff(z.r0) / z.n**2)


def build_reihe(G):
    """Fehler der Gleichung und der beiden Näherungen gegen N, doppelt logarithmisch; Marken N* und 2·N*, Rauten beim gewählten N."""
    ns = [z.n for z in G.zellen]
    fig = go.Figure()
    reihen = list(zip(*(_fehler(z) for z in G.zellen)))
    farben = (C.COLOR_GLEICHUNG, C.COLOR_ERSTE, C.COLOR_ZWEITE)
    for name, farbe, werte in zip(("Gleichung (0. Ordnung)", "1. Ordnung", "2. Ordnung"), farben, reihen):
        fig.add_trace(go.Scatter(x=ns, y=_pos(werte), mode="lines+markers", line=dict(color=farbe, width=2.5), name=name, hovertemplate="N = %{x}: Fehler %{y:.2e}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[G.n] * 3, y=_pos(_fehler(G.aktuell)), mode="markers", marker=dict(color=list(farben), size=12, symbol="diamond", line=dict(color="#222222", width=1)),
                             name=f"gewähltes N = {G.n}", hovertemplate="N = %{x}: Fehler %{y:.2e}<extra></extra>"))
    for wert, name in ((G.n_stern, "N*"), (2 * G.n_stern, "2·N*")):
        if C.RASTER_N[0] <= wert <= C.RASTER_N[-1]:
            fig.add_vline(x=wert, line=dict(color="rgba(120,120,120,0.8)", dash="dot"), annotation_text=name, annotation_position="top")
    fig.update_xaxes(title_text="Größe N", type="log")
    fig.update_yaxes(title_text="Betrag des Fehlers", type="log", exponentformat="power")
    return _base(fig)


def build_vorzeichen(V):
    """N·(E[x] − x*) gegen N und die Leitordnung c (waagerechte Linie)."""
    ns = [n for n, _w in V.kurve]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=[w for _n, w in V.kurve], mode="lines+markers", line=dict(color=C.COLOR_EXAKT, width=2.5), name="exakt: N·(E − x*)",
                             hovertemplate="N = %{x}: %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[ns[0], ns[-1]], y=[V.c, V.c], mode="lines", line=dict(color=C.COLOR_ERSTE, width=2, dash="dash"), name="Leitordnung c = F″G/(4F′²)"))
    fig.add_hline(y=0, line=dict(color="rgba(120,120,120,0.6)", width=1))
    fig.add_trace(go.Scatter(x=[V.n], y=[V.n * V.luecke], mode="markers", marker=dict(color=C.COLOR_GLEICHUNG, size=12, symbol="diamond"), name=f"gewähltes N = {V.n}"))
    fig.update_xaxes(title_text="Größe N", type="log")
    fig.update_yaxes(title_text="N·(E[x] − x*)")
    return _base(fig)


def build_kosten(K):
    """Simulationsmittel mit dem Band ± 3 Standardfehler gegen die Marken x*, x* + c/N, x* + c/N + d/N² und den exakten Wert."""
    sim = K.sim
    namen = ("Gleichung x*", "1. Ordnung", "2. Ordnung", "exakt")
    werte = (K.xs, K.a1, K.a2, K.exakt)
    farben = (C.COLOR_GLEICHUNG, C.COLOR_ERSTE, C.COLOR_ZWEITE, C.COLOR_EXAKT)
    fig = go.Figure()
    for name, w, f in zip(namen, werte, farben):
        fig.add_trace(go.Scatter(x=[w], y=[0], mode="markers", marker=dict(color=f, size=14, symbol="line-ns-open", line=dict(width=3)), name=f"{name} = {w:.5f}",
                                 hovertemplate=f"{name} = {w:.5f}<extra></extra>"))
    if math.isfinite(sim.se) and math.isfinite(sim.mittel):
        fig.add_trace(go.Scatter(x=[sim.mittel], y=[0], mode="markers", marker=dict(color=C.COLOR_SIM, size=11), name=f"Simulation {sim.mittel:.5f}",
                                 error_x=dict(type="constant", value=3 * sim.se, color=C.COLOR_SIM, thickness=2), hovertemplate="Simulation = %{x:.5f}<extra></extra>"))
    fig.update_xaxes(title_text="Anteil der Befallenen (Mittelwert; Balken der Simulation: ± 3 Standardfehler)")
    fig.update_yaxes(visible=False, range=[-1, 1])
    return _base(fig, 260)
