"""Perceptron — wo hört eine Gerade auf zu reichen?

Sebastian Hanisch - Operations Research und Machine Learning

Erstes Stück (Wurzel) der "Neuronale Netze"-Reihe der "Konzepte"-Reihe:
Perceptron -> MLP+Backpropagation -> {CNN, RNN -> LSTM -> Attention/Transformer}.
Diese App zeigt die klassische Perceptron-Lernregel (Rosenblatt 1958): auf
linear trennbaren Daten konvergiert sie beweisbar in endlich vielen Schritten
(Satz von Block und Novikoff, zitiert nach Freund und Schapire 1999), auf dem
XOR-Muster trennt keine Gerade die Klassen - beides hier selbst nachgerechnet.

Lauffähig mit: streamlit run app.py
"""
import numpy as np
import streamlit as st

import pc_constants as C
import pc_evaluation as ev
import pc_perceptron as perc
import pc_presets as pr
import pc_visualization as viz

st.set_page_config(page_title="Perceptron", layout="wide")


@st.cache_data(show_spinner=False)
def _analyse(mode, n, seed, eta, max_epochs, gap):
    settings = ev.Settings(mode=mode, n=n, seed=seed, eta=eta, max_epochs=max_epochs, gap=gap)
    return ev.analyse(settings)


@st.cache_data(show_spinner=False)
def _margin_sweep():
    return ev.margin_sweep()


def _german(x: float, digits: int = 0) -> str:
    s = f"{x:,.{digits}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


st.title("🧠 Perceptron — wo hört eine Gerade auf zu reichen?")
st.markdown(
    "Ein Perceptron ist der einfachste lernende Klassifikator: eine Gerade "
    "(bzw. Hyperebene), die per **Fehler-getriebener Regel** so lange verschoben "
    "wird, bis alle Punkte richtig liegen. Zwei Fragen stehen im Zentrum: "
    "Wie schnell konvergiert das, wenn eine trennende Gerade existiert? "
    "Und was passiert, wenn keine existiert?"
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/perceptron-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Stellen Sie sich Punkte auf einem Plan vor, rote und blaue. Gesucht ist eine gerade Linie, die die roten von den blauen trennt. Das **Perceptron** findet sie durch Ausprobieren. Es beginnt ohne sinnvolle Linie und geht die Punkte der Reihe nach durch. Liegt ein Punkt auf der falschen Seite, schiebt es die Linie ein Stück so, dass dieser Punkt der richtigen Seite näher kommt. Ein Durchgang durch alle Punkte heißt **Epoche**. Gibt es in einer Epoche keinen Fehler mehr, ist das Verfahren fertig (Fachleute sagen: es **konvergiert**).

Lässt sich überhaupt eine Gerade finden, die beide Farben trennt, ist das Verfahren nach endlich vielen Korrekturen fertig. Die Theorie nennt dafür eine Obergrenze. Sie steigt, wenn der Abstand zwischen den Punktwolken sinkt; in der Demo war selbst beim kleinsten einstellbaren Abstand nur ein kleiner Bruchteil davon nötig. Beim **XOR-Muster** liegen gleiche Farben diagonal gegenüber. Dann trennt keine Gerade die Farben, und das Perceptron kommt in der Demo nicht zur Ruhe: In jeder Epoche bleiben Fehler, und die Linie schwankt weiter.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/perceptron-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.caption(
    "Wurzel der 'Neuronale Netze'-Reihe. Folgestücke (alle gebaut): "
    "MLP+Backpropagation, CNN, RNN, LSTM, Attention/Transformer."
)

with st.expander("So funktioniert die Perceptron-Lernregel", expanded=True):
    st.markdown(
        "1. Starte mit Gewichten $w=0$, Bias $b=0$.\n"
        "2. Gehe die Punkte der Reihe nach durch. Für jeden Punkt $(x_i, y_i)$ "
        "mit $y_i \\in \\{-1, +1\\}$: berechne die (funktionale) Marge $y_i (w \\cdot x_i + b)$.\n"
        "3. Ist die Marge $\\le 0$ (Punkt falsch oder genau auf der Grenze), "
        "korrigiere: $w \\leftarrow w + \\eta\\, y_i x_i$, $b \\leftarrow b + \\eta\\, y_i$.\n"
        "4. Ein Durchlauf (Epoche) ohne eine einzige Korrektur = **Konvergenz**."
    )

st.caption("🎯 Schnellstart – ein Klick lädt ein durchgerechnetes Beispiel:")
preset_cols = st.columns(len(C.PRESETS))
for col, (key, preset) in zip(preset_cols, C.PRESETS.items()):
    with col:
        st.button(preset["label"], help=preset["help"], on_click=pr.apply_preset, args=(key,),
                   use_container_width=True)

st.caption("🔗 Die Adresszeile speichert deine Einstellungen als Permalink.")

pr.load_permalink_settings()
pr.init_session_state_defaults()
ss = st.session_state

with st.sidebar:
    st.header("⚙️ Einstellungen")
    mode = st.radio(
        "Datenmodus", C.MODES, format_func=lambda m: C.MODE_LABELS[m],
        key="widget_mode", index=C.MODES.index(ss["mode"]),
        on_change=pr.store_from_widget, args=("mode",),
    )
    ss["mode"] = mode
    b = pr.bounds(mode)
    gap_value = min(max(ss["gap"], b["gap_min"]), b["gap_max"])
    gap = st.slider(
        "Abstand der Zentren (gap)", b["gap_min"], b["gap_max"], gap_value, step=0.05,
        key="widget_gap", on_change=pr.store_from_widget, args=("gap",),
        help="Streuung ist fest (1,0 bzw. 0,6); dieser Regler steuert direkt die Marge γ.",
    )
    ss["gap"] = gap
    n = st.slider("Anzahl Punkte n", C.N_MIN, C.N_MAX, ss["n"], step=4,
                  key="widget_n", on_change=pr.store_from_widget, args=("n",))
    ss["n"] = n
    eta = st.slider("Lernrate η", C.ETA_MIN, C.ETA_MAX, ss["eta"], step=0.1,
                    key="widget_eta", on_change=pr.store_from_widget, args=("eta",))
    ss["eta"] = eta
    max_epochs = st.slider("Max. Epochen", C.MAX_EPOCHS_MIN, C.MAX_EPOCHS_MAX, ss["max_epochs"],
                           step=50, key="widget_max_epochs",
                           on_change=pr.store_from_widget, args=("max_epochs",))
    ss["max_epochs"] = max_epochs
    seed = st.number_input("Seed", value=ss["seed"], step=1,
                           key="widget_seed", on_change=pr.store_from_widget, args=("seed",))
    ss["seed"] = seed
    st.button("🎲 Zufälliger Seed", on_click=pr.randomize_seed)

pr.sync_query_params(dict(mode=mode, n=n, seed=seed, eta=eta, max_epochs=max_epochs, gap=gap))

with st.spinner("Rechne..."):
    out = _analyse(mode, n, int(seed), eta, max_epochs, gap)
scenario = out["scenario"]
result = out["result"]

st.markdown("---")
st.subheader("🎯 Konvergenz Schritt für Schritt")

max_step = len(result.errors_per_epoch)
step = st.select_slider("Epoche", options=list(range(1, max_step + 1)), value=max_step,
                        key=f"step_{mode}_{n}_{seed}_{gap}_{max_epochs}")
w_b = result.w_history[step - 1]
w_step, b_step = w_b[:-1], w_b[-1]
x_range, y_range = viz.data_bounds(scenario.X)

col_left, col_right = st.columns([3, 2])
with col_left:
    fig_boundary = viz.build_boundary_figure(
        scenario.X, scenario.y, w_step, b_step, x_range, y_range,
        title=f"Entscheidungsgrenze nach Epoche {step}",
    )
    st.plotly_chart(fig_boundary, key=f"boundary_{mode}_{step}_{n}_{seed}_{gap}_{max_epochs}",
                    use_container_width=True)
with col_right:
    fig_errors = viz.build_errors_figure(result.errors_per_epoch, current_epoch=step)
    st.plotly_chart(fig_errors, key=f"errors_{mode}_{step}_{n}_{seed}_{gap}_{max_epochs}",
                    use_container_width=True)

st.markdown("---")
st.subheader("🎯 Was am Ende steht")
m1, m2, m3 = st.columns(3)
m1.metric("Konvergiert?", "Ja" if result.converged else "Nein (Max. Epochen erreicht)")
m2.metric("Epochen bis zum Ende", f"{result.epochs}")
m3.metric("Updates insgesamt", f"{_german(result.updates)}")

if mode == C.MODE_TRENNBAR:
    c1, c2, c3 = st.columns(3)
    c1.metric("Marge γ (exakt)", f"{out['gamma']:.3f}")
    c2.metric("R = max‖x‖", f"{out['R']:.2f}")
    c3.metric("Novikoff-Schranke (R/γ)²", f"{_german(out['novikoff_bound'])}")
    strict_bound = (out["R"] ** 2 + 1) / out["gamma"] ** 2
    st.caption(
        f"Reale Updates: {result.updates}. Richtgröße (R/γ)²: {_german(out['novikoff_bound'], 1)}; mit mitlernendem Bias ist erst (R²+1)/γ² = {_german(strict_bound, 1)} "
        "eine sichere Obergrenze. Sie begrenzt den schlechtesten Fall und sagt die Zahl der Updates nicht voraus."
    )
else:
    osc = ev.oscillation_metric(result)
    o1, o2, o3 = st.columns(3)
    o1.metric("Min. Fehlerzahl (letzte 200 Epochen)", f"{osc['min_errors_in_tail']}")
    o2.metric("Fehlerzahl je 0?", "Nein" if osc["never_zero_errors"] else "Ja (Bug!)")
    o3.metric("Gewichtsänderung/Epoche (letzte 200)",
              f"{osc['delta_min']:.2f} – {osc['delta_max']:.2f}")
    st.caption(
        "Die Gewichte stabilisieren sich nicht (Änderungsnorm bleibt deutlich über 0) — "
        "das Perceptron oszilliert endlos, statt nur langsam zu konvergieren."
    )

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    "| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |\n"
    "|---|---|---|\n"
    "| Daten sind exakt linear trennbar | Perceptron oszilliert endlos statt zu konvergieren "
    "(siehe XOR-Modus) | MLP + Backpropagation (nächstes Stück) |\n"
    "| Feste Reihenfolge der Punkte je Epoche | Andere Reihenfolge kann andere, "
    "gleich gültige Trennebenen liefern (Perceptron ist nicht eindeutig) | — |\n"
    "| Marge γ > 0 bekannt/konstruierbar | In der Praxis unbekannt — die Schranke "
    "ist dann nur a-posteriori auswertbar | — |\n"
)

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/perceptron-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind Punkte $x_i$, jeweils mit einer Klasse $y_i$ aus $\{-1,+1\}$. Gesucht sind Gewichte $w$ und ein Bias $b$, sodass das Vorzeichen von $w \cdot x_i + b$ bei jedem Punkt die Klasse trifft. Die Linie $w \cdot x + b = 0$ trennt dann die beiden Klassen.

| Symbol | Bedeutung |
|---|---|
| $x_i$, $y_i$ | Punkt $i$ (zwei Koordinaten) und seine Klasse, $-1$ oder $+1$ |
| $w$, $b$ | Gewichte und Bias: legen die Lage und Richtung der Trenngeraden fest |
| $\eta$ | Lernrate: Schrittweite, mit der die Gerade bei einem Fehler verschoben wird |
| $y_i (w \cdot x_i + b)$ | Marge des Punktes: positiv, wenn er richtig liegt, null oder negativ bei einem Fehler |
| $w^*$, $b^*$ | eine trennende Gerade, deren Existenz die Schranke voraussetzt |
| $\gamma$ | Marge der Daten: kleinster Abstand eines Punktes zur trennenden Geraden |
| $R$ | größte Entfernung eines Punktes vom Ursprung, $R=\max_i \lVert x_i\rVert$ |
| $(R/\gamma)^2$ | Richtgröße aus der Novikoff-Schranke; mit mitlernendem Bias wie hier ist erst $(R^2+1)/\gamma^2$ eine sichere Obergrenze für die Zahl der Korrekturen |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/perceptron-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Update-Regel** (Rosenblatt 1958): für $(x_i, y_i)$ mit $y_i \in \{-1,+1\}$, falls
$y_i(w \cdot x_i + b) \le 0$: $w \leftarrow w + \eta y_i x_i,\ b \leftarrow b + \eta y_i$.

**Novikoff-Schranke** (Novikoff 1962): existiert eine Trennebene mit Marge
$\gamma = \min_i y_i(w^\* \cdot x_i + b^\*)/\|w^\*\|$ und ist $R = \max_i \|x_i\|$,
dann macht die Perceptron-Regel höchstens $(R/\gamma)^2$ Fehler (Updates) bis zur
Konvergenz - streng gilt das für Trennebenen durch den Ursprung bzw. ohne Bias-Update;
lernt der Bias wie hier mit, ist er eine Zusatzkoordinate mit Wert 1, und die strenge
Schranke lautet $(R^2+1)/\gamma^2$. Die Demo zeigt $(R/\gamma)^2$ als Richtgröße (die
strenge Schranke ist um den Faktor $1+1/R^2$ größer). Hier wird die Trennebene $w=(1,0), b=0$ konstruktiv verwendet
(gap > 2·spread garantiert Trennbarkeit), ihre exakte Marge ist
$\gamma = \text{gap}/2 - \text{spread}$ — kein SVM/LP-Fit nötig.
"""
    )
    sweep = _margin_sweep()
    st.plotly_chart(viz.build_margin_sweep_figure(sweep), key="margin_sweep_chart",
                    use_container_width=True)
    st.caption(
        "Je kleiner die Marge γ, desto größer die Richtgröße (R/γ)². In diesem Sweep "
        f"({sweep[0]['n_seeds']} Seeds je Stufe) sind es höchstens {max(r['max_updates'] for r in sweep)} Updates (siehe Tabelle im README)."
    )
    st.markdown(
        "**Quelle (gelesen):** Freund, Y. und Schapire, R. E. (1999). "
        "[*Large Margin Classification Using the Perceptron Algorithm*](https://cseweb.ucsd.edu/~yfreund/papers/LargeMarginsUsingPerceptron.pdf): "
        "Perceptron-Regel und Theorem 1 (Block, Novikoff). Rosenblatt (1958) und Novikoff (1962) sind hier nach dieser Arbeit zitiert."
    )
    st.caption(
        "Implementiert in `pc_perceptron.py` (Lernregel), `pc_scenario.py` (Daten), "
        "`pc_evaluation.py` (Schranke, Sweep), `pc_visualization.py` (Plots)."
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Neuronale Netze: vom Perceptron zum Transformer](https://sebastianhanisch.net/konzepte-neuronale-netze.html)."
)
