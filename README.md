# Die bessere Gleichung: 1/N-Korrektur – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-korrektur-endliches-n-demo.streamlit.app/)**

Demo der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“, Linie „Mittelfeld gegen Agenten“.
**Mittelfeld** heißt hier die **Gleichung für den Mittelwert**: Statt jeden einzelnen Betrieb zu verfolgen, schreibt man eine Gleichung für den Anteil x der befallenen Betriebe an (dx/dt = F(x)) und liest den Mittelwert an ihrem Ruhepunkt x* ab.
Das hat nichts mit einem Stellplatzfeld zu tun. Die Demo fragt, **wie weit der echte Mittelwert bei endlich vielen Betrieben (N) neben dieser Gleichung liegt**, auf welcher Seite, und **wie viel eine Korrektur der Größe 1/N davon gutmacht**.
Das Vehikel ist ein **Verbund aus N erfundenen Betrieben**, von denen jeder „befallen“ oder „gesund“ ist (eine Ansteckung im Betriebsverbund, keine Aussage über reale Seuchen).
Experiment 4 zeigt zusätzlich, wie viele Simulationsschritte man braucht, um die Lücke überhaupt zu sehen.

## Warum dieses Problem

Die Gleichung für den Mittelwert ist für N gegen unendlich gedacht. Bei endlichem N stimmt sie nicht genau, und man möchte wissen, ob eine kleine Korrektur reicht und ab welchem N die Gleichung selbst genügt.
Kernfrage: **Wie weit liegt die Gleichung beim Mittelwert der noch laufenden Epidemien daneben, und löst die 1/N-Korrektur dieses Stück der Lücke, oder macht sie es bei kleinem N schlechter?**
Antwort der Demo, mit den Voraussetzungen unten in der Tabelle: Der Mittelwert liegt für großes N **unter** x* (bei R0 nahe 1 noch deutlich: R0 = 1,1, N = 640: 16,2 % von x*); die Korrektur holt ab etwa dem Doppelten einer Schwelle N* mehr als die Hälfte der Lücke (R0 = 1,2 bis 10 auf allen ganzen N gemessen; bei R0 = 1,1 auf dem Raster ab N = 480, etwa 2,1 · N*), darunter macht sie es teils schlechter.

## Modell

* **Zeitstetiges SIS:** N Betriebe, I davon befallen. Ansteckungsrate b = R0 · I · (N − I) / N, Genesungsrate d = I (Zeit in Genesungsdauern), gut durchmischt, exponentielle Genesung. I = 0 ist absorbierend: die Epidemie stirbt irgendwann aus.
* **Gleichung für den Mittelwert:** F(x) = R0 · x · (1 − x) − x mit dem Ruhepunkt x* = 1 − 1/R0 (nur für R0 > 1).
* **„Der Mittelwert“ heißt hier immer: bedingt auf Überleben, quasistationär.** Ein Mittel über alle Läufe, in dem Ausgestorbene als 0 zählen, sinkt mit der Zeit auf null. Die Wahrheit ist deshalb die **quasistationäre Verteilung (QSD)** von I auf 1 bis N: der Eigenvektor der Generatormatrix der noch laufenden Zustände, mit der Aussterberate λ1 als kleinstem Eigenwert. Das Aussterben selbst erfasst keine Korrektur.
* **Näherungen:** x* (Gleichung), a1 = x* + c/N mit c = −1/(R0 − 1) (1. Ordnung) und a2 = a1 + d/N² mit d = −R0 (R0 + 1)/(R0 − 1)³ (2. Ordnung); N* = d/c = R0 (R0 + 1)/(R0 − 1)². Allgemein ist c = F″ · G/(4 F′²) mit G = (Ansteckungs- plus Genesungsrate)/N im Ruhepunkt; das ist die **Leitordnung für großes N** in einer Dimension und gilt bei kleinem N nicht.
* **Gelöster Anteil:** k = 1 − |E − a| / |E − x*| mit dem exakten Mittelwert E. k < 0 heißt: schlechter als die Gleichung. Liegt E fast genau auf x* (|E − x*| < 0,1 · |a1 − x*|, eine Konvention dieser Demo), ist k nicht lesbar und wird nicht angezeigt.
* **„ab N“** heißt immer: für alle größeren N der genannten Menge (Raster oder alle ganzen N). **„Die Gleichung genügt“** heißt: Lücke höchstens 5 % von x* (Konvention dieser Demo), **„dauerhaft“**: für alle größeren N der Menge.
* Die Formeln und ein Handbeispiel (N = 2) stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Exakte QSD** (`kfn_qsd.py`): dichte Eigenzerlegung (`numpy.linalg.eigh`) der mit √(b_k · d_(k+1)) symmetrisierten Tridiagonalmatrix; live bis N = 640. N = 960 und 1280 liegen eingefroren in `kfn_eingefroren.json` (Erzeuger und Prüfung `kfn_freeze.py`).
  Der Eigenwert λ1 wird nur **ab 10⁻⁸ angezeigt** (Konvention dieser Demo; die dichte Zerlegung hat gegen die Summenformel für 1/λ1 einen absoluten Fehler von etwa 3 · 10⁻¹⁴, unterhalb von etwa 10⁻¹³ ist sie Rauschen; ein Test prüft λ1 > −10⁻¹⁰); die Lebensdauer 1/λ1 zeigt die App nur dort.
* **Raster:** 7 Werte von R0 (1,1 / 1,2 / 1,5 / 2 / 3 / 5 / 10) × 17 Werte von N (4 bis 1280) = 119 Zellen, davon 105 bis N = 640 (live); dazu ein **Feinraster aller ganzen N** von 2 bis 300 (bei R0 = 1,1 bis 420). Zählungen stehen getrennt für beide.
* **Simulation** (`kfn_sim.py`, nur für Experiment 4): gleichmäßigte Kette (Λ = N (R0 + 1)²/(4 R0)), **ein SplitMix64-Wert je Schritt und Lauf** (`kfn_rng.py`, wörtliche Kopie der Vorlage), Start bei round(N · x*), Einschwingen 10 Zeiteinheiten, Messung alle 0,5 Zeiteinheiten. Gezählt wird in **Lauf-Schritten insgesamt** (Summe über alle Läufe).
  Die vektorisierte Fassung ist bitgleich zur Schleife über einzelne Werte (Test). z = (Simulation − Vergleichswert)/Standardfehler; „aufgelöst“ heißt |z| ≥ 3 (Konvention dieser Demo).
* **Kontrollmodelle** (nur Experiment 3, `kfn_modelle.py`): konvexe Drift F = κ (1 − x)² − x (κ = 1 und 3; stationäre Verteilung ohne Absorption, kein „Befall“) und kubische Drift F = κ x (1 − x)² − x (κ = 4, QSD). Sie zeigen, dass die Seite der Lücke bei großem N der Krümmung F″ folgt.
* **Experimente:** (1) Lücke zur Gleichung und 5-%-Regel, (2) gelöster Anteil der 1. und 2. Ordnung über N, (3) das Vorzeichen, (4) Kosten, die Lücke in der Simulation zu sehen. Jedes Experiment endet in einem Verdikt (grün, blau, gelb) mit den genannten Zahlen; die QSD-Bedingung steht in den Verdikten der Experimente 1 und 3 (dort beim SIS und bei der kubischen Drift). **Schnellstart:** neun Voreinstellungen in der Seitenleiste setzen jeden Regler; **📄 PDF erstellen** schreibt Einstellungen und Verdikte erst auf Klick.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: zeitstetiges SIS wie oben, exakte QSD (bedingt auf Überleben), Genesungsrate 1. „Raster“ = die 7 × 17 Zellen, „fein“ = alle ganzen N. Exakte Zahlen haben keinen Zufall; Simulationszahlen stehen als Verteilung über feste Zufalls-Seeds.
Alle Zahlen stammen aus den genannten Tests (`tests/test_raster.py`, `tests/test_claims.py`, `tests/test_presets.py`, `tests/test_algorithm.py`).

| Frage | Befund | Test |
|---|---|---|
| Wie weit liegt die Gleichung daneben? | SIS, R0 = 2: Lücke 11,3 % von x* bei N = 20, 2,7 % bei N = 80, 0,9 % bei N = 240. R0 = 3, N = 40: 2,0 % (genügt). R0 = 1,1, N = 640: 16,2 % (genügt nicht). R0 = 10, N = 640: 0,02 %. Die **relative Lücke wächst zuerst**: R0 = 1,5: 6,1 % bei N = 15, 0,96 % bei N = 640. | `test_einzelzellen_der_experimente`, `test_relative_luecke_waechst_zuerst` |
| Auf welcher Seite? | SIS, ganze N: der Mittelwert liegt **unter** x* ab N = 142 / 44 / 12 / 6 / 4 / 3 / 2 (R0 = 1,1 / 1,2 / 1,5 / 2 / 3 / 5 / 10); davor darüber oder genau gleich (R0 = 3, N = 3: E = 2/3 = x* exakt; R0 = 2, N = 2: √2/2 ≈ 0,707 gegen x* = 0,5). Über x* in 21 von 119 Rasterzellen, alle bei N/N* ≤ 0,67. | `test_feinraster_vorzeichen_und_reichweite`, `test_n3_r0_3_genau_auf_x_stern`, `test_zaehlungen_ueber_das_ganze_raster` |
| Wird N · (E − x*) zu c? | SIS, N = 640: −2,05 / −1,01 / −0,502 gegen c = −2 / −1 / −0,5 (R0 = 1,5 / 2 / 3); N² · (E − a1) = −31,7 / −6,12 / −1,51 gegen d = −30 / −6 / −1,5. **Nicht monoton:** der Betrag hat sein Maximum bei N = 81 / 30 / 14 / 8 / 5 (R0 = 1,5 bis 10, ganze N). | `test_n_mal_luecke_naehert_sich_c_und_n_quadrat_mal_fehler_d`, `test_n_luecke_unter_c_ab_und_maximum_des_betrags` |
| Wie viel macht die 1. Ordnung gut? | SIS, ganze N: mehr als die **Hälfte** der Lücke ab N = 129 / 30 / 12 / 6 / 4 / 3 (R0 = 1,2 / 1,5 / 2 / 3 / 5 / 10), das sind 1,95 bis 2,2 · N*; mehr als **90 %** erst ab N = 175 / 69 / 34 / 21 / 15 (R0 = 1,5 bis 10), das sind 11,0 bis 11,7 · N*. R0 = 2: k1 = 0,88 bei N = 20, 0,92 bei N = 80, 0,97 bei N = 240, nur 0,13 bei N = 10. | `test_feinraster_ab_werte`, `test_einzelzellen_der_experimente` |
| Wann macht die Korrektur es schlechter? | SIS, Raster: k1 < 0 in 30 von 119 Zellen (davon 5 mit E fast genau auf x*, dort ist k nicht lesbar; k1 > 0 in 89 von 119, in 75 von 105), alle bei N/N* ≤ 1,39; auf allen ganzen N der sieben Raster-R0 bis N/N* = 1,56. R0 = 1,5, N = 20: k1 = −0,81, die 2. Ordnung k2 = −2,92. | `test_zaehlungen_ueber_das_ganze_raster`, `test_k1_negativ_nur_bei_kleinem_n_durch_n_stern_auf_dem_raster` |
| Und die 2. Ordnung? | SIS, Raster: k2 < 0 in 34 von 119 Zellen (alle bei N ≤ 640, davon dieselben 5 mit nicht lesbarem k), k2 > k1 in 77 von 119. R0 = 2, N = 10: k1 = +0,13, k2 = −0,99. | `test_zaehlungen_ueber_das_ganze_raster`, `test_einzelzellen_der_experimente` |
| Wann genügt die Gleichung (≤ 5 %)? | SIS, **dauerhaft** ab N = 139 / 48 / 19 / 9 / 2 (R0 = 1,5 / 2 / 3 / 5 / 10, ganze N bis 300); auf dem Raster ab N = 960 / 160 / 60 / 20 / 10 / 4 (R0 = 1,2 bis 10), bei R0 = 1,1 bis N = 1280 nie. **Zufallstreffer** am Vorzeichenwechsel (auf dem Raster ≤ 5 %, bei größerem N wieder darüber): (R0 = 1,1; N = 120), (1,1; 160), (1,2; 40), (1,5; 10), (2; 6). | `test_ab_werte_auf_dem_17_raster`, `test_feinraster_ab_werte`, `test_fuenf_zufallstreffer_am_vorzeichenwechsel` |
| Folgt die Seite der Krümmung F″? | Im SIS und bei der kubischen Drift nur für großes N; bei der konvexen Drift (ohne Absorption) bei jedem getesteten N von 2 bis 300 (zwei Modelle, κ = 1 und 3). Konvexe Drift (kein Befall): c = +0,0764 (κ = 1) und +0,1306 (κ = 3), E > x* für alle N = 2 bis 300. Kubische Drift κ = 4: c = −0,25, aber E ≥ x* für N = 2 bis 5. SIS mit R0 = 1,5: E ≥ x* für N = 2 bis 11. | `test_konvexe_drift_c_und_seite`, `test_kubische_drift_c_und_seite`, `test_sis_r0_1_5_ueber_x_stern_bis_n_11` |
| Wie lange läuft die Epidemie? | SIS, R0 = 2: λ1 = 0,085 (N = 10), 0,015 (20), 4,9 · 10⁻⁴ (40), 3,3 · 10⁻⁷ (80); Lebensdauer bei N = 40 rund 2040 Genesungsdauern. Auf dem Raster ist λ1 in 50 von 119 Zellen unter 10⁻⁸ (dort zeigt die App keine Lebensdauer), kein Wert unter −10⁻¹⁰. | `test_lambda_werte_bei_r0_2`, `test_lebensdauer_n_40_r0_2_in_genesungszeiten`, `test_lambda_zaehlungen_auf_dem_raster` |
| Was kostet es, die Lücke zu sehen? | SIS, R0 = 2, N = 80, z = 3, Lauf-Schritte insgesamt aus der exakten Lücke: 5,4 · 10⁴ (Gleichung) / 7,8 · 10⁶ (1. Ordnung) / 2,5 · 10⁸ (2. Ordnung). Die 2. Ordnung braucht 2,3 · 10¹⁰ bei N = 160, 1,7 · 10¹² bei N = 320 und 1,1 · 10¹⁴ bei N = 640, je Verdopplung das 68- bis 91-Fache. Führungsordnung: rund 10,1 · N² (Gleichung) und 0,28 · N⁴ (1. Ordnung). Alle diese Schrittzahlen stammen aus der Führungsordnung der Varianz, nicht aus einer Simulation; im Mittel der Zufalls-Seeds 1 bis 20 liegt der Standardfehler der Simulation bei N = 80 mit 5,4 · 10⁻⁴ etwa 15 % über dem Modell (4,7 · 10⁻⁴), die Schrittzahlen sind also um rund 30 % zu klein. | `test_schritte_aus_der_exakten_luecke`, `test_schrittzahlformeln_und_koeffizienten`, `test_standardfehler_der_simulation_liegt_15_prozent_ueber_dem_modell` |
| Sieht die Simulation die Lücke? | SIS, R0 = 2, N = 80, 256 Läufe × 20 000 Schritte (5,1 · 10⁶ Lauf-Schritte), Zufalls-Seeds 1 bis 20: die Lücke zur Gleichung ist in **20 von 20** Seeds aufgelöst (\|z\| 20,9 bis 28,1); die Lücke zur 1. Ordnung nur in einem Teil der Seeds (\|z\| ≥ 3; Zufalls-Seeds 1 bis 20: **1 von 20**, Zufalls-Seeds 21 bis 120: **23 von 100**), im Mittel der Seeds 1 bis 20 z = −2,0; zur exakten QSD liegt die Simulation in allen 20 Seeds bei \|z\| ≤ 2,4. Zufalls-Seed 4711 (Voreinstellung): z = −22,3 gegen x*, −0,7 gegen a1, +1,3 gegen exakt. | `test_voreinstellung_ueber_20_zufalls_seeds`, `test_erste_ordnung_bei_den_seeds_21_bis_120`, `test_voreinstellung_bei_zufalls_seed_4711` |
| Gegenfall der Simulation | SIS, R0 = 2, N = 80, 64 Läufe × 300 000 Schritte = 1,9 · 10⁷ Lauf-Schritte (über der Live-Grenze, deshalb eingefroren), Zufalls-Seed 13579: z = −53,2 gegen x*, −3,6 gegen a1 (hier aufgelöst, aber nur mit viel mehr Schritten), +0,95 gegen exakt. | `test_gegenfall_eingefroren` |

Die Zählungen aus der Tabelle stehen als Ganzes in `test_zaehlungen_ueber_das_ganze_raster`: über E > x* / E < x* / k1 > 0 / k1 < 0 / k2 > k1 / k2 < 0 sind es 21 / 98 / 89 / 30 / 77 / 34 in 119 und 21 / 84 / 75 / 30 / 63 / 34 in 105 Zellen.
Die Voreinstellungen in der Seitenleiste (Ausgangswerte, Gleichung daneben, Korrektur schlechter, Gleichung genügt, Ohne Effekt, Genügt nicht, Zufällig nahe, Sehr kleines N, Kubische Drift) zeigen je einen dieser Fälle; ihre Zahlen belegt `tests/test_presets.py`.

## Ehrliche Grenzen

* **Nur ein Modell.** Das SIS (eine Dimension, Sprünge ±1, gut durchmischt, exponentielle Genesung) und zwei Kontrollmodelle; **kein Supermarkt mit Warteschlangen, kein SIR, keine Netze**. Dass die Einseitigkeit von Simulationen in anderen Modellen aus derselben Krümmung folgt, ist hier **nicht gezeigt**; „die Simulation liegt über der Gleichung“ ist kein Gesetz (im SIS liegt der Mittelwert ab N ≥ 12 bei R0 = 1,5 darunter).
* **Bereich:** R0 von 1,1 bis 10 und N bis 1280 (fein bis 300, bei R0 = 1,1 bis 420); R0 nahe 1, R0 ≤ 1 und nicht exponentielle Genesung sind nicht untersucht. Die „ab N“-Werte des Rasters hängen an den Rasterstufen, die der ganzen N am Feinraster.
* **Die Korrektur betrifft nur den Mittelwert der noch laufenden Epidemien.** Das Aussterben holt keine 1/N-Korrektur zurück; unterhalb von λ1 = 10⁻⁸ zeigt die App keine Lebensdauer (Konvention).
* **Konventionen:** „genügt“ (5 %), „aufgelöst“ (|z| ≥ 3) und „k nicht lesbar“ (Nenner unter einem Zehntel der Verschiebung) sind Festlegungen dieser Demo, keine Größen aus der Literatur. Die 5-%-Zählungen hängen an der Schwelle.
* **Die Simulation ist nur Kostenzeuge.** Die Zahlen für die 2. Ordnung stammen aus der exakten Lücke mit der Führungsordnung der Varianz (bei kleinem N ein Richtwert), nicht aus einer Simulation; die Formel 0,28 · N⁴ gilt für die 1. Ordnung und liegt bei N = 80 mit 1,2 · 10⁷ beim 1,5-Fachen der Rechnung aus der exakten Lücke (7,8 · 10⁶; `test_formel_liegt_bei_n_80_das_anderthalbfache_ueber_der_exakten_luecke`). Einzelne Zufalls-Seeds streuen stark (|z| gegen a1 bei den Zufalls-Seeds 1 bis 20 von 0,4 bis 3,2).
* **Rechenzeit:** gerechnet wurde lokal; die Rechenzeit auf Streamlit Cloud ist nicht gemessen (Annahme: drei- bis fünfmal langsamer, deshalb Live-Obergrenze 8 · 10⁶ Lauf-Schritte und N = 640).
* **Literatur:** N. Gast, B. Van Houdt, *A Refined Mean Field Approximation*, Proceedings of the ACM on Measurement and Analysis of Computing Systems 1(2), Artikel 33 (2017), [frei bei HAL](https://inria.hal.science/hal-01622054) (gelesen: Abschnitte 1 bis 3, Beweise nicht durchgearbeitet). Ihr Satz 3.1 gibt den Vorfaktor von 1/N aus erster und zweiter Ableitung der Drift und einer Lyapunov-Gleichung an; in einer Dimension und ohne N-abhängige Drift ergibt das c = F″ · G/(4 F′²) (`test_vorfaktor_c_gleicht_der_lyapunov_formel_von_gast_und_van_houdt`). **Das SIS deckt der Satz aber nicht ab:** er verlangt einen einzigen Ruhepunkt, auf den alle Anfangswerte exponentiell zulaufen (das SIS hat daneben x = 0), und spricht über die stationäre Verteilung (beim SIS liegt sie ganz auf 0), nicht über die quasistationäre. Dass c hier für großes N trotzdem passt, ist an der exakten Verteilung gerechnet (Tabelle oben), nicht aus dem Satz abgeleitet. Die Momentenrechnung der Demo ist eine eigene Rechnung; eine Neuheitsaussage wird nicht gemacht.
* **Nachbarn:** `power-of-d-demo` zeigt am Supermarkt, dass die Simulation dort über dem Grenzwert liegt, und rechnet keine verbesserte Näherung; `surrogate-queue-demo` lässt ein Hybrid den Rest zu einer Näherung lernen. Hier wird der Rest für den SIS-Fall hergeleitet; beide Fälle sind hier nicht gerechnet.

## Verifikation

Die Suite hat 275 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12.

* **Kern gegen Handrechnung** (`tests/test_algorithm.py`): N = 2 in geschlossener Form (λ1 = 2 − √2, E = √2/2), N = 3 mit R0 = 2 (E = 0,59824) und R0 = 3 (E = 2/3 = x* exakt), Raten, Koeffizienten c und d, k-Anteil, Schrittzahlen von Hand.
* **Orakel** (`tests/test_oracle_korrektur_endliches_n.py`): QSD gegen das Potenzverfahren der gleichmäßigten Kette und gegen den nicht symmetrisierten Eigenlöser, N = 3 in Brüchen (charakteristisches Polynom), konvexe Drift in `fractions`, die exakten Momentengleichungen je Zelle, Lebensdauer gegen ein lineares Gleichungssystem, stationäre Verteilung bei winzigem λ1 mit eigenem Logarithmus-Weg, vektorisierte Simulation bitgleich zur Schleife, Simulationsmittel gegen die QSD innerhalb vier Standardfehlern, Schrittzahl gegen die Herleitung.
* **Raster** (`tests/test_raster.py`): jede Absolutaussage der Tabelle am ganzen Raster (119 und 105 Zellen) und am Feinraster; die eingefrorene Datei gegen eine frische Rechnung (`kfn_freeze.py --check`).
* **Eigenschaften, Randfälle, Verdikte, Presets, Layout, App** (`tests/test_eigenschaften_korrektur.py`, `test_edge_cases.py`, `test_verdicts.py`, `test_presets.py`, `test_layout.py`, `test_app.py`): QSD summiert 1, λ1 > −10⁻¹⁰, Nenner nahe null, Verdikt je Zweig und je Voreinstellung, jeder Regler an Minimum und Maximum, Permalink, PDF.
* **Simulation** (`tests/test_sim.py`): SplitMix64 gegen bekannte Folge und Handrechnung, Determinismus, Hash-Seed-Unabhängigkeit, Lauf am Regler-Maximum.
* **Footer und Laufzeit-Importe** (`tests/test_footer.py`, `tests/test_runtime_imports.py`).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App (vier Experimente, Verdikte, PDF) |
| `kfn_constants.py` | Regler-Grenzen, feste Annahmen, Schwellen, Raster, Farben, Presets |
| `kfn_qsd.py` | Kern: Raten, quasistationäre Verteilung, Eigenwert, Lebensdauer aus Summen |
| `kfn_modelle.py` | SIS und die beiden Kontrollmodelle: Drift, Ruhepunkt, Ableitungen, Verteilung, Mittelwert |
| `kfn_naeherung.py` | c, d, N*, 1. und 2. Ordnung, gelöster Anteil k |
| `kfn_sim.py` | Simulation der gleichmäßigten Kette (SplitMix64, vektorisiert) |
| `kfn_kosten.py` | Lauf-Schrittzahlen für z = 3 |
| `kfn_rng.py` | SplitMix64 (Kopie der Vorlage) |
| `kfn_evaluation.py` | Zellen, Raster, Auswertung der vier Experimente und alle Verdikte |
| `kfn_freeze.py`, `kfn_eingefroren.json` | Erzeuger und Datei der eingefrorenen Zahlen (N = 960 und 1280, Zählungen, Feinraster, Gegenfall) |
| `kfn_layout.py` | Fester Kopf (Stylesheet) |
| `kfn_presets.py` | Permalink, Presets (Schnellstart, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `kfn_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `kfn_pdf_export.py` | PDF-Bericht (erst auf Klick) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Handrechnung, Orakel, Raster, Eigenschaften, Randfälle, Verdikte, Presets, Layout, AppTest, Simulation, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Supermarkt, SIR, Netze:** nicht gerechnet (siehe Grenzen); ein Experiment dazu kopierte nur die Simulation einer anderen Demo.
* **Resummierte Näherung** (die 1/N-Reihe in geschlossener Form fortgesetzt): bricht bei kleinem N, deshalb nicht aufgenommen.
* **3. Ordnung und andere Beobachtungsgrößen** als der Mittelwert: nicht untersucht.
* **Kein scipy** in der App: die dichte Eigenzerlegung genügt bis N = 640; N = 960 und 1280 sind eingefroren.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
