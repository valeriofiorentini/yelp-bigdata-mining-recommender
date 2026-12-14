import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.app_state import Ctx
from dashboard.constants import (
    CM_NOTEBOOK,
    LDA_TOPICS,
    SAMPLE_REVIEWS,
    UNCERTAIN_HIGH,
    UNCERTAIN_LOW,
)
from dashboard.ml.sentiment_classifier import analyze_sentiment
from dashboard.ui.colors import AXIS, NEGATIVE, POSITIVE
from dashboard.ui.components import card_header, show_fig, style_fig
from dashboard.ui.italian_format import esc, fmt_dec, fmt_int, fmt_pct


def _load_example() -> None:
    """copia l'esempio scelto nel campo di testo."""
    choice = st.session_state.get("sent_example")
    if choice:
        st.session_state["review_text"] = SAMPLE_REVIEWS[choice]


def _input(ctx: Ctx) -> dict | None:
    """esempi, campo di testo e pulsante analizza; restituisce l'ultimo risultato."""
    st.pills("Esempi", list(SAMPLE_REVIEWS), key="sent_example", on_change=_load_example)
    with st.form("sentiment_form", border=False):
        text = st.text_area("Recensione", key="review_text", height=120,
                            placeholder="es. Great pizza, friendly staff and fast service.")
        go_btn = st.form_submit_button("Analizza", type="primary", icon=":material/psychology:")
    if go_btn:
        if text.strip():
            st.session_state["sent_result"] = analyze_sentiment(ctx.models, text)
        else:
            st.session_state.pop("sent_result", None)
            st.warning("Scrivi una recensione prima di avviare l'analisi.")
    res = st.session_state.get("sent_result")
    if res and not res["model"]:
        st.caption("Stima euristica: i modelli del Notebook 03 non sono stati trovati.")
    elif res:
        st.caption(
            "La percentuale dice quanto il modello è sicuro che la recensione sia positiva, non quanto è "
            "entusiasta. Parole forti come «delicious» o «love» la alzano molto; parole comuni come «like» "
            "o «service» pesano poco o in negativo, perché compaiono spesso anche nelle recensioni "
            "negative. Il modello conosce solo l'inglese."
            + (f" Parole ignorate perché sconosciute al modello: {', '.join(res['unknown'][:8])}."
               if res.get("unknown") else "")
        )
    return res


def _terms_fig(terms: pd.DataFrame) -> go.Figure:
    """contributo al logit dei termini più pesanti, in blu verso positivo e in rosso verso negativo."""
    fig = go.Figure()
    for name, mask, color in [("Verso positivo", terms["w"] > 0, POSITIVE),
                              ("Verso negativo", terms["w"] <= 0, NEGATIVE)]:
        fig.add_bar(
            x=terms.loc[mask, "w"], y=terms.loc[mask, "term"], orientation="h", name=name,
            marker=dict(color=color, cornerradius=4),
            hovertemplate="<b>%{y}</b><br>contributo %{x:+.3f}<extra>" + name + "</extra>",
        )
    style_fig(fig, height=max(220, 26 * len(terms) + 90), horizontal=True)
    fig.update_layout(
        showlegend=True, barmode="relative", bargap=0.35,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=12)),
        margin=dict(l=4, r=12, t=30, b=4),
    )
    fig.update_yaxes(categoryorder="array", categoryarray=terms["term"].tolist())
    fig.update_xaxes(title_text="Contributo al logit (TF-IDF × coefficiente)",
                     zeroline=True, zerolinecolor=AXIS, zerolinewidth=1)
    return fig


def _result(res: dict | None) -> None:
    """probabilità, giudizio e termini decisivi; tra 40% e 60% la recensione è mostrata come incerta."""
    if not res:
        st.info("Scegli un esempio o scrivi una recensione, poi premi **Analizza**: qui compaiono la "
                "probabilità che sia positiva e le parole che hanno pesato di più.",
                icon=":material/psychology:")
        return
    prob = res["prob"]
    uncertain = UNCERTAIN_LOW <= prob <= UNCERTAIN_HIGH
    lean = "positivo" if prob >= 0.5 else "negativo"
    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        st.metric("Probabilità che sia positiva", fmt_pct(prob), width=250)
        if uncertain:
            st.badge(f"Incerto, di poco {lean}", icon=":material/balance:", color="orange")
        elif prob >= 0.5:
            st.badge("Sentiment positivo", icon=":material/thumb_up:", color="green")
        else:
            st.badge("Sentiment negativo", icon=":material/thumb_down:", color="red")
    if uncertain:
        t = res["terms"]
        pos_w = ", ".join(f"«{w}»" for w in t.loc[t["w"] > 0].sort_values("w", ascending=False)["term"].head(2))
        neg_w = ", ".join(f"«{w}»" for w in t.loc[t["w"] < 0].sort_values("w")["term"].head(2))
        why = (f" Qui le parole positive ({pos_w}) e quelle negative ({neg_w}) quasi si annullano."
               if pos_w and neg_w else "")
        st.caption(
            f"Il modello etichetta «positiva» ogni recensione sopra il 50%, ma tra "
            f"{fmt_pct(UNCERTAIN_LOW, 0)} e {fmt_pct(UNCERTAIN_HIGH, 0)} la differenza è minima: "
            f"è come un testa o croce, tipico delle recensioni miste.{why}"
        )
    terms = res["terms"]
    if not terms.empty:
        st.markdown("**Termini che hanno pesato di più**")
        show_fig(_terms_fig(terms), "fig-terms")


def _metrics_card(sent_m: dict) -> None:
    """f1, roc-auc, precision, recall e tempi del notebook 03."""
    card_header("Prestazioni sul test set",
                f"{fmt_int(sent_m.get('test_samples', 9000))} recensioni di test. Positiva = 4-5 stelle, "
                "negativa = 1-2 stelle; le recensioni da 3 stelle sono escluse.")
    m1, m2 = st.columns(2, gap="small")
    m1.metric("F1-score", fmt_dec(sent_m.get("f1_score", 0.9696), 3))
    m2.metric("ROC-AUC", fmt_dec(sent_m.get("roc_auc", 0.9862), 3))
    m3, m4 = st.columns(2, gap="small")
    m3.metric("Precision", fmt_dec(sent_m.get("precision", 0.9548), 3))
    m4.metric("Recall", fmt_dec(sent_m.get("recall", 0.9849), 3))
    st.caption(f"Addestramento in {fmt_dec(sent_m.get('train_time_s', 0.39), 2)} s · "
               f"inferenza in {fmt_dec(sent_m.get('inference_time_s', 0.00303) * 1000, 1)} ms "
               "sull'intero test set.")


def _cm_cell(n: int, tot: int, cls: str, ok: bool) -> str:
    """una casella della matrice di confusione, verde se giusta e rossa se sbagliata."""
    mark = "✓ giuste" if ok else "✗ sbagliate"
    return (f'<div class="cm-cell {"ok" if ok else "ko"}"><span class="cm-n">{fmt_int(n)}</span>'
            f'<span class="cm-p">{mark}, {fmt_pct(n / tot)} delle {cls}</span></div>')


def _confusion_card(sent_m: dict) -> None:
    """matrice di confusione: righe = voto vero, colonne = risposta del modello."""
    card_header("Matrice di confusione",
                "Le stesse recensioni di test, divise secondo il voto vero e la risposta del modello.")
    (tn, fp), (fn, tp) = sent_m.get("confusion_matrix") or CM_NOTEBOOK
    n_neg, n_pos = tn + fp, fn + tp
    st.markdown(
        '<div class="cm">'
        '<div></div>'
        '<div class="cm-head">Il modello dice<br><b>negativa</b></div>'
        '<div class="cm-head">Il modello dice<br><b>positiva</b></div>'
        '<div class="cm-side">Era<br><b>negativa</b></div>'
        + _cm_cell(tn, n_neg, "negative", True) + _cm_cell(fp, n_neg, "negative", False)
        + '<div class="cm-side">Era<br><b>positiva</b></div>'
        + _cm_cell(fn, n_pos, "positive", False) + _cm_cell(tp, n_pos, "positive", True)
        + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Ogni riga è il voto vero, ogni colonna la risposta del modello: in verde le risposte giuste "
        f"({fmt_int(tn + tp)} su {fmt_int(n_neg + n_pos)}). L'errore più comune è in alto a destra: "
        f"{fmt_int(fp)} recensioni negative su {fmt_int(n_neg)} prese per positive, perché le positive "
        f"sono il {fmt_pct(n_pos / (n_neg + n_pos), 0)} del test e il modello tende a dire «positiva»."
    )


def _topics_card(sent_m: dict) -> None:
    """i topic lda del notebook 03 con le loro parole più probabili."""
    card_header(f"Topic delle recensioni (LDA, {sent_m.get('num_topics', 5)} topic)",
                "Parole più probabili per ogni topic, dal Notebook 03. «ve» e «don» vengono da "
                "contrazioni come I've e don't.")
    cards = "".join(
        f'<div class="topic"><div class="topic-id">Topic {i}</div>'
        f'<div class="topic-name">{esc(name)}</div>'
        + "".join(f'<span class="chip">{esc(w)}</span>' for w in words) + "</div>"
        for i, (name, words) in enumerate(LDA_TOPICS, start=1)
    )
    st.markdown(f'<div class="topic-grid">{cards}</div>', unsafe_allow_html=True)


def render(ctx: Ctx) -> None:
    """tab sentiment: classificatore dal vivo, metriche, matrice di confusione e topic.

    alla prima apertura c'è già l'esempio «mista» analizzato.
    """
    if "review_text" not in st.session_state and "sent_result" not in st.session_state:
        st.session_state["sent_example"] = "Mista"
        st.session_state["review_text"] = SAMPLE_REVIEWS["Mista"]
        st.session_state["sent_result"] = analyze_sentiment(ctx.models, SAMPLE_REVIEWS["Mista"])

    with st.container(border=True, key="card-sent"):
        card_header("Prova il classificatore",
                    "Logistic Regression su TF-IDF (unigrammi e bigrammi). Scrivi una recensione in inglese.")
        c_in, c_out = st.columns([2, 3], gap="large")
        with c_in:
            res = _input(ctx)
        with c_out:
            _result(res)

    m_col, cm_col = st.columns(2, gap="medium")
    with m_col, st.container(border=True, key="card-sent-metrics", height="stretch"):
        _metrics_card(ctx.sent_m)
    with cm_col, st.container(border=True, key="card-sent-cm", height="stretch"):
        _confusion_card(ctx.sent_m)
    with st.container(border=True, key="card-topics"):
        _topics_card(ctx.sent_m)
