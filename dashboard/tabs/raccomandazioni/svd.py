import numpy as np
import streamlit as st

from dashboard.app_state import Ctx
from dashboard.loading.catalog_and_models import latent_space
from dashboard.ml import collaborative_filtering as cf
from dashboard.tabs.raccomandazioni.scelta_locale import (
    Choice,
    keep_filter,
    knn_features,
)
from dashboard.ui.components import card_header, result_rows, results_table
from dashboard.ui.italian_format import fmt_int, fmt_pct


def _live(ctx: Ctx, choice: Choice) -> None:
    """locali apprezzati dagli stessi utenti: correlazione tra i vettori latenti del modello svd."""
    df, s = ctx.df, ctx.cf_core["svd"]
    r = df.loc[choice.ref]
    card_header(
        "Locali apprezzati dagli stessi utenti",
        f"TruncatedSVD del Notebook 04 (svd_model.joblib, {s['k']} componenti) sulla matrice "
        f"{fmt_int(len(s['rows']))} locali × {fmt_int(s['n_users'])} utenti. Il punteggio è la "
        "correlazione tra i vettori latenti dei due locali, come in recommend_svd. "
        "Non dipende da chi lo chiede: per lo stesso locale la lista è uguale per tutti; "
        "i consigli su misura per un utente sono in Neural CF (Keras).",
    )
    pos = np.flatnonzero(s["rows"] == choice.ref)
    if pos.size == 0:
        covered = ctx.sel[ctx.sel.index.isin(s["rows"])].nlargest(4, "review_count")
        msg = ("Il modello collaborativo copre solo i 2.500 locali più recensiti del dataset e "
               "questo non è tra quelli.")
        if not covered.empty:
            msg += " Nella selezione ci sono, per esempio: " + ", ".join(covered["name"]) + "."
        st.info(msg, icon=":material/info:")
    else:
        corr = s["z"] @ s["z"][pos[0]]
        keep = keep_filter(df, choice)
        picked = []
        for j in np.argsort(-corr):
            i = int(s["rows"][j])
            if i < 0 or (choice.svd_city and df.at[i, "city"] != r["city"]) or not keep(i):
                continue
            picked.append((i, float(corr[j])))
            if len(picked) >= choice.top_k:
                break
        if picked:
            results_table(result_rows(df, [i for i, _ in picked], [c for _, c in picked], "Correlazione"),
                          "Correlazione",
                          "Correlazione tra i vettori latenti: vicino a 1 se i due locali piacciono "
                          "agli stessi utenti.")
        else:
            st.info("Nessun locale trovato: togli «SVD: solo locali della stessa città» nelle opzioni avanzate.")
    st.caption(
        f"Matrice ricostruita da {cf.RATINGS_FILE}: la varianza spiegata ricalcolata "
        f"({fmt_pct(s['var'], 2)}) è quella del notebook, quindi utenti e locali sono gli stessi."
    )


def _from_features(ctx: Ctx, choice: Choice, features: np.ndarray) -> None:
    """senza il modello del notebook: spazio latente a 16 componenti costruito sulle feature dei locali."""
    df, svd_m = ctx.df, ctx.svd_m
    r = df.loc[choice.ref]
    z, var = latent_space(features)
    card_header(
        "Locali vicini nello spazio latente",
        f"TruncatedSVD a 16 componenti sulle feature dei locali (varianza spiegata "
        f"{fmt_pct(var)}), poi similarità coseno tra i vettori latenti.",
    )
    sims = z @ z[choice.ref]
    order = np.argsort(-sims)
    mask_city = (df["city"] != r["city"]).to_numpy() if choice.svd_city else np.ones(len(df), bool)
    keep = keep_filter(df, choice)
    picked = []
    for i in order:
        if mask_city[i] and keep(int(i)):
            picked.append((int(i), float(sims[i])))
            if len(picked) >= choice.top_k:
                break
    results_table(result_rows(df, [i for i, _ in picked], [s for _, s in picked], "Affinità"),
                  "Affinità", "Similarità coseno nello spazio a 16 componenti SVD.")
    st.caption(
        "Nel Notebook 04 la TruncatedSVD è applicata alla matrice utenti × locali "
        f"(182.276 valutazioni, {fmt_int(svd_m.get('components', 30))} componenti, varianza spiegata "
        f"{fmt_pct(svd_m.get('explained_variance', 0.2248))}). Per usarla qui serve "
        f"{cf.RATINGS_FILE} (vedi la scheda Neural CF), quindi lo spazio latente è costruito sugli "
        "attributi dei locali."
    )


def render(ctx: Ctx, choice: Choice) -> None:
    """scheda svd: modello del notebook se disponibile, altrimenti spazio latente delle feature."""
    features = knn_features(ctx)
    if ctx.svd_live:
        _live(ctx, choice)
    elif features is not None:
        _from_features(ctx, choice, features)
    else:
        card_header("Fattori latenti (SVD)")
        st.info("Servono le feature del modello content_knn_model.joblib, che non è disponibile.")
