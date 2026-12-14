from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.app_state import Ctx
from dashboard.ui.colors import YELP_RED
from dashboard.ui.components import card_header
from dashboard.ui.italian_format import chips_html, esc, fmt_dec, fmt_int


@dataclass
class Choice:
    ref: int
    top_k: int
    skip_chain: bool
    svd_city: bool


def choose_reference(ctx: Ctx) -> Choice:
    """form con il locale di riferimento, il numero di consigli e le opzioni avanzate."""
    df, sel = ctx.df, ctx.sel
    with st.container(border=True, key="card-rec-form"):
        card_header("Locale di riferimento",
                    f"Scegli uno dei {fmt_int(len(sel))} locali della selezione: "
                    "i più recensiti sono in cima.")
        with st.form("rec_form", border=False):
            options = sel.sort_values("review_count", ascending=False).index.tolist()
            f1, f2 = st.columns([3, 1], gap="small", vertical_alignment="bottom")
            ref = f1.selectbox(
                "Locale", options,
                format_func=lambda i: f"{df.at[i, 'name']} — {df.at[i, 'address'] or df.at[i, 'city']}",
            )
            top_k = f2.number_input("Quanti consigli", min_value=3, max_value=15, value=6, step=1)
            with st.expander("Opzioni avanzate", icon=":material/tune:"):
                st.caption("Cambiano i consigli di KNN e SVD. Il modello Keras ha le sue opzioni nella sua scheda.")
                skip_chain = st.checkbox(
                    "Un solo locale per nome (niente catene)", value=True,
                    help="Toglie dai consigli i locali con lo stesso nome di quello scelto e i doppioni tra "
                         "loro. Senza, partendo da uno Starbucks i consigli sarebbero soprattutto altri "
                         "Starbucks: simili per forza, ma inutili.",
                )
                if ctx.svd_live:
                    svd_city = st.checkbox(
                        "SVD: solo locali della stessa città", value=True,
                        help="L'SVD consiglia i locali recensiti dagli stessi utenti, che spesso viaggiano: "
                             "senza questa opzione possono uscire locali di altre città, per esempio da "
                             "Philadelphia a New Orleans. Il KNN invece cerca sempre in tutto il dataset.",
                    )
                else:
                    svd_city = st.checkbox(
                        "SVD: mostra solo locali di altre città", value=True,
                        help="Senza il modello SVD del notebook i consigli vengono dallo spazio latente delle "
                             "feature: con questa opzione si vedono solo locali di altre città.",
                    )
            st.form_submit_button("Trova locali simili", type="primary", icon=":material/search:")
    return Choice(ref=ref, top_k=int(top_k), skip_chain=skip_chain, svd_city=svd_city)


def show_reference(df: pd.DataFrame, ref: int) -> None:
    """scheda del locale di riferimento: indirizzo, stelle, recensioni, prezzo e categorie."""
    r = df.loc[ref]
    with st.container(border=True, key="card-ref"):
        price = f" · {'&#36;' * int(r['price'])}" if pd.notna(r["price"]) else ""
        ref_cats = [c.strip() for c in r["categories"].split(",") if c.strip()]
        st.markdown(
            f'<div class="ref-name">{esc(r["name"])}</div>'
            f'<div class="ref-meta">{esc(r["address"])}, {esc(r["city"])} · '
            f'<span style="color:{YELP_RED};font-weight:600">★ {fmt_dec(r["stars"])}</span> · '
            f'{fmt_int(r["review_count"])} recensioni{price}</div>{chips_html(ref_cats, 12)}',
            unsafe_allow_html=True,
        )


def keep_filter(df: pd.DataFrame, choice: Choice) -> Callable[[int], bool]:
    """esclude il locale scelto e, se richiesto, i doppioni con lo stesso nome (catene)."""
    seen = {df.at[choice.ref, "name"]}

    def keep(i: int) -> bool:
        if i == choice.ref:
            return False
        if choice.skip_chain:
            name = df.at[i, "name"]
            if name in seen:
                return False
            seen.add(name)
        return True
    return keep


def knn_features(ctx: Ctx) -> np.ndarray | None:
    """matrice delle feature dei locali salvata nel modello knn, se è allineata al catalogo."""
    knn = ctx.models["knn"]
    features = getattr(knn, "_fit_X", None) if knn is not None else None
    return features if features is not None and features.shape[0] == len(ctx.df) else None
