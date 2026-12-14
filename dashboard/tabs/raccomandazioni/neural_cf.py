import time

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.app_state import Ctx
from dashboard.ml import collaborative_filtering as cf
from dashboard.tabs.raccomandazioni import profilo_utente
from dashboard.tabs.raccomandazioni.profilo_utente import user_name
from dashboard.tabs.raccomandazioni.scelta_locale import Choice
from dashboard.ui.components import card_header, result_rows, results_table
from dashboard.ui.italian_format import esc, fmt_dec, fmt_int

SORT_COLS = {"Più recensioni": ["n", "mean"], "Più fan": ["fans", "n"], "Più amici": ["n_friends", "n"]}


def _user_order(users: pd.DataFrame, has_prof: bool) -> list[int]:
    """utenti ordinati per recensioni nel modello, fan o amici su yelp."""
    sort_by = "Più recensioni"
    if has_prof:
        sort_by = st.segmented_control(
            "Ordina gli utenti", ["Più recensioni", "Più fan", "Più amici"],
            default="Più recensioni", key="dl_sort",
            help="**Più recensioni**: chi ha dato più voti ai locali del modello, cioè quanto scrive. "
                 "**Più fan**: chi ha più fan su Yelp, persone che seguono le sue recensioni senza "
                 "essere ricambiate (come i follower). **Più amici**: chi ha più amici su Yelp, "
                 "un'amicizia reciproca; in cima c'è anche il primo influencer della rete del Notebook 02.",
        ) or "Più recensioni"
    if sort_by == "Più recensioni":
        return users.index.tolist()
    return users.sort_values(SORT_COLS[sort_by], ascending=False).index.tolist()


def _user_form(ctx: Ctx, order_u: list[int]) -> tuple[int, int, bool]:
    """form con l'utente, il numero di consigli e il filtro sulla città principale."""
    users, user_ids = ctx.cf_core["users"], ctx.cf_core["user_ids"]
    has_prof = "fans" in users.columns

    def user_label(u: int) -> str:
        parts = [user_name(users, user_ids, u), f"{fmt_int(users.at[u, 'n'])} valutazioni", str(users.at[u, "city"])]
        if has_prof and pd.notna(users.at[u, "fans"]):
            parts.append(f"{fmt_int(users.at[u, 'fans'])} fan")
        if users.at[u, "sna"]:
            parts.append("influencer")
        return " · ".join(parts)

    with st.form("keras_form", border=False):
        u1, u2 = st.columns([3, 1], gap="small", vertical_alignment="bottom")
        u_sel = u1.selectbox(
            "Utente", order_u, format_func=user_label,
            help=f"I {fmt_int(len(users))} utenti del modello. La città è quella in cui hanno "
                 "recensito di più." + (" Yelp mostra solo il nome di battesimo." if has_prof else
                                        " Senza yelp_cf_users.parquet gli utenti hanno solo un codice "
                                        "anonimo (vedi scripts_test/build_cf_users.py)."),
        )
        k_dl = u2.number_input("Quanti consigli", min_value=3, max_value=15, value=6, step=1, key="k_dl")
        dl_city = st.checkbox("Solo locali della città principale dell'utente", value=True)
        st.form_submit_button("Consiglia", type="primary", icon=":material/recommend:")
    return u_sel, int(k_dl), dl_city


def _recommend(df: pd.DataFrame, pred: np.ndarray, item_rows: np.ndarray, rated: set[int],
               city: str | None, k: int) -> list[tuple[int, float]]:
    """i k locali con il voto previsto più alto, non ancora valutati e senza doppioni di nome."""
    seen_names: set[str] = set()
    picked = []
    for j in np.argsort(-pred):
        i = int(item_rows[j])
        if i < 0 or int(j) in rated or (city is not None and df.at[i, "city"] != city):
            continue
        if df.at[i, "name"] in seen_names:
            continue
        seen_names.add(df.at[i, "name"])
        picked.append((i, float(pred[j])))
        if len(picked) >= k:
            break
    return picked


def _live_metrics(ctx: Ctx, latency_ms: float) -> None:
    """rmse e mae ricalcolati ora, tempo di addestramento del notebook e latenza misurata ora."""
    k, dl_m, n_b = ctx.cf_core["keras"], ctx.dl_m, ctx.cf_core["n_b"]
    d1, d2, d3, d4 = st.columns(4, gap="small")
    test_help = (f"Ricalcolato ora sulle {fmt_int(k['n_test'])} valutazioni di test "
                 "(split 80/20 del notebook).")
    d1.metric("RMSE", fmt_dec(k["rmse"], 3), help=test_help, border=True)
    d2.metric("MAE", fmt_dec(k["mae"], 3), help=test_help, border=True)
    d3.metric("Addestramento", f"{fmt_dec(dl_m.get('train_time_s', 10.09), 1)} s",
              help="Tempo misurato nel Notebook 04.", border=True)
    d4.metric("Latenza", f"{fmt_dec(latency_ms, 1)} ms", border=True,
              help=f"Tempo per stimare il voto dell'utente su tutti i {fmt_int(n_b)} "
                   "locali, calcolato ora con i pesi del modello. Nel notebook, con "
                   f"model.predict, servivano {fmt_dec(dl_m.get('infer_time_ms', 396.07), 0)} ms.")


def _recs_card(df: pd.DataFrame, picked: list[tuple[int, float]], dl_city: bool) -> None:
    """tabella dei consigli con il voto previsto."""
    card_header("Consigli per questo utente", "Locali non ancora valutati con il voto previsto più alto.")
    if not picked:
        st.info("Nessun locale da consigliare: togli il filtro sulla città.")
        return
    rows_dl = result_rows(df, [i for i, _ in picked], [p for _, p in picked], "Previsto",
                          bounds=(1.0, 5.0)).drop(columns=["Recensioni"])
    if dl_city:
        rows_dl = rows_dl.drop(columns=["Città"])
    results_table(rows_dl, "Previsto", "Voto stimato dal modello per questo utente (limitato alla scala 1-5).",
                  stars=True)


def _reference_vote(df: pd.DataFrame, ref: int, item_rows: np.ndarray, uh: pd.DataFrame,
                    pred: np.ndarray) -> None:
    """voto previsto per il locale di riferimento, accanto a quello reale se l'utente l'ha votato."""
    ref_pos = np.flatnonzero(item_rows == ref)
    if not ref_pos.size:
        st.caption("Il locale di riferimento non è tra i 2.500 coperti dal modello, quindi non c'è "
                   "una previsione per lui.")
        return
    j = int(ref_pos[0])
    real = uh.loc[uh["b"] == j, "stars"]
    real_txt = (f"l'utente gli ha dato {fmt_dec(real.mean(), 0)} ★" if len(real)
                else "l'utente non l'ha valutato")
    st.markdown(
        f"Voto previsto per il locale di riferimento, **{esc(df.at[ref, 'name'])}**: "
        f"**{fmt_dec(float(np.clip(pred[j], 1, 5)), 2)} ★** ({real_txt})."
    )


def _live(ctx: Ctx, choice: Choice, metrics_row) -> None:
    """modello keras dal vivo: scelta dell'utente, profilo, consigli e voto per il locale di riferimento."""
    df, core = ctx.df, ctx.cf_core
    users, item_rows = core["users"], core["item_rows"]
    order_u = _user_order(users, "fans" in users.columns)
    u_sel, k_dl, dl_city = _user_form(ctx, order_u)

    t0 = time.perf_counter()
    pred = cf.keras_predict(core["keras"]["w"], np.full(core["n_b"], u_sel), np.arange(core["n_b"]))
    latency_ms = (time.perf_counter() - t0) * 1000
    uh = core["hist"][core["hist"]["u"] == u_sel]
    home = users.at[u_sel, "city"]
    picked = _recommend(df, pred, item_rows, set(uh["b"].tolist()), home if dl_city else None, k_dl)

    with metrics_row:
        _live_metrics(ctx, latency_ms)
    col_h, col_r = st.columns([2, 3], gap="medium")
    with col_h, st.container(border=True, key="card-dl-user"):
        profilo_utente.render(df, users, core["user_ids"], u_sel, uh, home)
    with col_r, st.container(border=True, key="card-dl-recs"):
        _recs_card(df, picked, dl_city)
    _reference_vote(df, choice.ref, item_rows, uh, pred)


def _metrics_only(ctx: Ctx, metrics_row) -> None:
    """senza indici ricostruiti: metriche del notebook e istruzioni per abilitare il modello."""
    core, dl_m = ctx.cf_core, ctx.dl_m
    with metrics_row:
        d1, d2, d3, d4 = st.columns(4, gap="small")
        d1.metric("RMSE", fmt_dec(dl_m.get("rmse", 0.9177), 3), border=True)
        d2.metric("MAE", fmt_dec(dl_m.get("mae", 0.7336), 3), border=True)
        d3.metric("Addestramento", f"{fmt_dec(dl_m.get('train_time_s', 10.09), 1)} s", border=True)
        d4.metric("Latenza", f"{fmt_dec(dl_m.get('infer_time_ms', 396.07), 0)} ms", border=True)
    if core["error"] or (core["keras"] is not None and not ctx.keras_live):
        detail = (f"RMSE ricalcolato {fmt_dec(core['keras']['rmse'], 3)} invece di "
                  f"{fmt_dec(dl_m.get('rmse', 0), 3)}" if core["keras"] else core["error"])
        st.warning(f"{cf.RATINGS_FILE} non corrisponde al modello salvato ({detail}). "
                   "Rigeneralo con lo script indicato sotto.", icon=":material/warning:")
    elif not core["has_keras"]:
        st.info("Manca keras_recommender.keras, salvato dal Notebook 04: qui ci sono solo le metriche.",
                icon=":material/info:")
    else:
        st.info(
            "Il modello keras_recommender.keras c'è, ma per usarlo servono gli indici di utenti e locali, "
            "che il Notebook 04 non salva. Si ricostruiscono dalle recensioni con:",
            icon=":material/info:",
        )
    if core["has_keras"]:
        st.code("uv run python -m scripts_test.build_cf_ratings /percorso/yelp_reviews.parquet", language="bash")


def _explainer(dl_m: dict) -> None:
    """dati, architettura e lettura del mae del modello."""
    with st.expander("Come funziona il modello", icon=":material/schema:"):
        st.markdown(
            "- **Dati:** 182.276 valutazioni dei 5.000 utenti più attivi sui 2.500 locali più recensiti, "
            "divise 80/20 tra training e test.\n"
            f"- **Architettura:** embedding di utente e locale a {dl_m.get('embedding_dim', 32)} dimensioni "
            "con bias, prodotto scalare più un ramo denso (Dense 32 ReLU, Dropout 0,2); Adam con "
            "learning rate 0,005 ed early stopping sulla validation loss.\n"
            f"- **Come leggere il MAE:** in media la previsione si discosta di "
            f"{fmt_dec(dl_m.get('mae', 0.7336), 2)} stelle dal voto reale.\n"
            "- **In questa dashboard:** i pesi vengono letti da keras_recommender.keras e il calcolo è "
            "fatto in NumPy, con lo stesso risultato di model.predict ma senza caricare TensorFlow."
        )


def render(ctx: Ctx, choice: Choice) -> None:
    """scheda neural collaborative filtering (keras)."""
    card_header("Neural Collaborative Filtering (Keras)",
                "Stima il voto che un utente darebbe a un locale, imparando embedding di utenti e locali.")
    metrics_row = st.container()
    if ctx.keras_live:
        _live(ctx, choice, metrics_row)
    else:
        _metrics_only(ctx, metrics_row)
    _explainer(ctx.dl_m)
