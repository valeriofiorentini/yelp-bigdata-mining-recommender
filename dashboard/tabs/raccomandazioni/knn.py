import numpy as np
import streamlit as st

from dashboard.app_state import Ctx
from dashboard.constants import GENERIC_CATS
from dashboard.tabs.raccomandazioni.scelta_locale import (
    Choice,
    keep_filter,
    knn_features,
)
from dashboard.ui.components import card_header, result_rows, results_table


def render(ctx: Ctx, choice: Choice) -> None:
    """locali con attributi più simili (knn del notebook 04); senza modello, per categorie in comune."""
    df = ctx.df
    r = df.loc[choice.ref]
    features = knn_features(ctx)
    keep = keep_filter(df, choice)
    if features is not None:
        card_header("Locali con attributi più simili",
                    f"NearestNeighbors con distanza coseno su {features.shape[1]} feature "
                    "(categorie, ambiente, pasti, parcheggio, prezzo...). Modello content_knn_model.joblib.")
        dists, idx = ctx.models["knn"].kneighbors(features[choice.ref:choice.ref + 1],
                                                  n_neighbors=min(choice.top_k * 5 + 1, len(df)))
        picked = [(int(i), 1.0 - float(d)) for d, i in zip(dists[0], idx[0]) if keep(int(i))][: choice.top_k]
    else:
        card_header("Locali con categorie più simili",
                    "Modello KNN non disponibile: similarità coseno tra gli insiemi di categorie.")
        ref_cats = {c.strip() for c in r["categories"].split(",") if c.strip()} - GENERIC_CATS
        pool = df[df["city"] == r["city"]]
        scores = pool["categories"].map(
            lambda c: len(ref_cats & ({x.strip() for x in c.split(",")} - GENERIC_CATS))
            / max(np.sqrt(len(ref_cats) * max(len(c.split(",")), 1)), 1e-9))
        picked = [(int(i), float(s)) for i, s in scores.sort_values(ascending=False).items()
                  if keep(int(i))][: choice.top_k]
    if picked:
        results_table(result_rows(df, [i for i, _ in picked], [s for _, s in picked], "Similarità"),
                      "Similarità", "1 − distanza coseno tra i vettori di feature.")
    else:
        st.info("Nessun locale simile trovato con queste opzioni.")
