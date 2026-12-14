import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.app_state import Ctx
from dashboard.ui.colors import INK, YELP_RED
from dashboard.ui.components import card_header, download_csv, show_fig, style_fig
from dashboard.ui.italian_format import fmt_dec, fmt_int, fmt_pct


def _bench_table(ctx: Ctx) -> pd.DataFrame:
    """una riga per modello della pipeline, con qualità, tempo di training e latenza."""
    net_m, sent_m, knn_m, svd_m, dl_m = ctx.net_m, ctx.sent_m, ctx.knn_m, ctx.svd_m, ctx.dl_m
    bench = pd.DataFrame([
        {"Modulo": "02 · Social network", "Modello": "NetworkX + Louvain",
         "Compito": "Comunità e utenti influenti",
         "Qualità": f"Densità {fmt_dec(net_m.get('density', 0.0560), 4)} · "
                    f"{net_m.get('num_communities', 3)} comunità",
         "Training (s)": net_m.get("train_time_s"), "Latenza (ms)": net_m.get("infer_time_ms")},
        {"Modulo": "03 · Sentiment", "Modello": "Logistic Regression (TF-IDF)",
         "Compito": "Polarità delle recensioni",
         "Qualità": f"F1 {fmt_dec(sent_m.get('f1_score', 0.9696), 3)} · "
                    f"AUC {fmt_dec(sent_m.get('roc_auc', 0.9862), 3)}",
         "Training (s)": sent_m.get("train_time_s", 0.39),
         "Latenza (ms)": sent_m.get("inference_time_s", 0.00303) * 1000},
        {"Modulo": "04 · Recommender", "Modello": "KNN content-based",
         "Compito": f"Similarità su {knn_m.get('n_features', 86)} feature",
         "Qualità": "Cosine similarity (nessuna metrica offline)",
         "Training (s)": knn_m.get("train_time_s", 0.18), "Latenza (ms)": knn_m.get("infer_time_ms", 50.0)},
        {"Modulo": "04 · Recommender", "Modello": "TruncatedSVD",
         "Compito": "Fattori latenti utenti × locali",
         "Qualità": f"Varianza spiegata {fmt_pct(svd_m.get('explained_variance', 0.2248))}",
         "Training (s)": svd_m.get("train_time_s", 1.13), "Latenza (ms)": svd_m.get("infer_time_ms", 45.9)},
        {"Modulo": "04 · Recommender", "Modello": "Keras NCF",
         "Compito": "Stima del voto utente-locale",
         "Qualità": f"RMSE {fmt_dec(dl_m.get('rmse', 0.9177), 3)} · MAE {fmt_dec(dl_m.get('mae', 0.7336), 3)}",
         "Training (s)": dl_m.get("train_time_s", 10.09), "Latenza (ms)": dl_m.get("infer_time_ms", 396.07)},
    ])
    bench[["Training (s)", "Latenza (ms)"]] = bench[["Training (s)", "Latenza (ms)"]].astype(float)
    net_local = pd.notna(bench.at[0, "Training (s)"])
    bench["Fonte tempi"] = ["Riesecuzione locale del Notebook 02" if net_local else "Non misurati"] + \
        ["Notebook (Colab)"] * (len(bench) - 1)
    bench["Etichetta"] = bench["Modello"]
    if net_local:
        bench.at[0, "Etichetta"] = "NetworkX + Louvain (locale)"
    return bench


def _network_note(net_m: dict, net_local: bool) -> str:
    """da dove vengono i tempi della rete, che il notebook 02 non misura."""
    if not net_local:
        return "Il Notebook 02 non misura i tempi dell'analisi di rete (scripts_test/time_network.py li ricava)."
    runs = net_m.get("train_runs_s", [])
    net_t = net_m.get("timing", {})
    return (f"I tempi della rete non sono nel Notebook 02: scripts_test/time_network.py li misura rieseguendo "
            f"il suo codice sugli stessi dati ({fmt_int(net_m.get('num_nodes', 1000))} nodi, "
            f"{fmt_int(net_m.get('num_edges', 27988))} archi, stessi influencer) su "
            f"{net_t.get('cpu', 'un PC locale')}, non su Colab: mediana di {len(runs) or 5} esecuzioni. "
            "Training = grafo + centralità + Louvain; latenza = un suggerimento di amicizia.")


def _bench_bar(values: pd.Series, labels: pd.Series, unit: str, digits: int) -> go.Figure:
    """barre orizzontali ordinate, con il valore scritto accanto."""
    order = values.sort_values().index
    fig = go.Figure(go.Bar(
        x=values[order], y=labels[order], orientation="h",
        marker=dict(color=YELP_RED, cornerradius=4),
        text=[f"{fmt_dec(v, digits)} {unit}" for v in values[order]], textposition="outside",
        cliponaxis=False, textfont=dict(color=INK, size=12),
        hovertemplate="<b>%{y}</b><br>%{x:,.2f} " + unit + "<extra></extra>",
    ))
    style_fig(fig, height=60 + 45 * len(values), horizontal=True).update_layout(
        margin=dict(l=4, r=70, t=10, b=4), bargap=0.5)
    fig.update_xaxes(range=[0, values.max() * 1.2])
    return fig


def _network_card(net_m: dict) -> None:
    """numeri del grafo di amicizie del notebook 02."""
    card_header("Rete sociale degli utenti (Notebook 02)",
                "Grafo di amicizie tra gli utenti più attivi, comunità trovate con Louvain.")
    a, b = st.columns(2, gap="small")
    a.metric("Nodi", fmt_int(net_m.get("num_nodes", 1000)))
    b.metric("Archi", fmt_int(net_m.get("num_edges", 27988)))
    c, d = st.columns(2, gap="small")
    c.metric("Densità", fmt_dec(net_m.get("density", 0.0560), 4))
    d.metric("Comunità", fmt_int(net_m.get("num_communities", 3)))


def _influencers_card(ctx: Ctx) -> None:
    """i 10 utenti con la degree centrality più alta, con il nome se c'è il profilo yelp."""
    card_header("Utenti più connessi", "Degree centrality: quota degli altri utenti del grafo con cui sono amici.")
    infl = pd.DataFrame(ctx.net_m.get("top_influencers", []))
    if infl.empty:
        st.info("network_metrics.json non disponibile.")
        return
    infl = infl.sort_values("degree_centrality")
    prof_all = ctx.cf_core.get("profiles")
    names = (prof_all["name"].reindex(infl["user_id"]).to_numpy() if prof_all is not None
             else [None] * len(infl))
    infl["label"] = [f"{n} ({u[:4]}…)" if isinstance(n, str) else u[:8] + "…"
                     for n, u in zip(names, infl["user_id"])]
    fig = go.Figure(go.Bar(
        x=infl["degree_centrality"], y=infl["label"], orientation="h",
        customdata=infl["user_id"], marker=dict(color=YELP_RED, cornerradius=4),
        text=[fmt_pct(v, 0) for v in infl["degree_centrality"]], textposition="outside",
        cliponaxis=False, textfont=dict(color=INK, size=12),
        hovertemplate="<b>%{customdata}</b><br>degree centrality %{x:.3f}<extra></extra>",
    ))
    style_fig(fig, height=330, horizontal=True).update_layout(margin=dict(l=4, r=48, t=10, b=4), bargap=0.35)
    fig.update_xaxes(range=[0, infl["degree_centrality"].max() * 1.18], tickformat=".0%")
    show_fig(fig, "fig-infl")


def _summary_card(svd_m: dict, dl_m: dict) -> None:
    """i tre recommender a confronto in poche righe."""
    card_header("In sintesi")
    st.markdown(
        "- **KNN content-based** usa solo gli attributi dei locali: funziona anche per locali senza "
        "recensioni (cold start) e ogni consiglio si spiega con le feature in comune.\n"
        "- **SVD** comprime la matrice utenti × locali in "
        f"{svd_m.get('components', 30)} fattori latenti e cattura gusti condivisi tra utenti. "
        f"Tra i tre recommender è il più veloce in inferenza ({fmt_dec(svd_m.get('infer_time_ms', 45.9), 0)} ms).\n"
        "- **Keras NCF** è l'unico dei tre valutato sulla previsione del voto: "
        f"RMSE {fmt_dec(dl_m.get('rmse', 0.9177), 2)} e MAE {fmt_dec(dl_m.get('mae', 0.7336), 2)}. "
        f"In cambio è il più lento: {fmt_dec(dl_m.get('train_time_s', 10.09), 0)} s di addestramento e "
        f"{fmt_dec(dl_m.get('infer_time_ms', 396.07), 0)} ms per richiesta."
    )


def render(ctx: Ctx) -> None:
    """tab benchmark: tabella dei modelli, tempi, rete sociale e sintesi."""
    bench = _bench_table(ctx)
    net_local = pd.notna(bench.at[0, "Training (s)"])
    with st.container(border=True, key="card-bench-table"):
        card_header("Modelli della pipeline",
                    "Tempi misurati nei notebook su Colab" + (", tranne la rete (vedi sotto)." if net_local else "."))
        shown = bench.drop(columns=["Fonte tempi", "Etichetta"])
        shown["Training (s)"] = bench["Training (s)"].map(lambda v: "—" if pd.isna(v) else fmt_dec(v, 2))
        shown["Latenza (ms)"] = bench["Latenza (ms)"].map(lambda v: "—" if pd.isna(v) else fmt_dec(v, 1))
        st.dataframe(shown, hide_index=True, width="stretch")
        st.caption(_network_note(ctx.net_m, net_local))
        download_csv(bench.drop(columns=["Etichetta"]), "yelp_benchmark_modelli.csv", key="csv-bench")

    timed = bench.dropna(subset=["Training (s)"])
    b1, b2 = st.columns(2, gap="medium")
    with b1, st.container(border=True, key="card-train"):
        card_header("Tempo di addestramento",
                    "Secondi: una esecuzione nel notebook" + (", la rete in locale (mediana)." if net_local else "."))
        show_fig(_bench_bar(timed["Training (s)"], timed["Etichetta"], "s", 2), "fig-train")
    with b2, st.container(border=True, key="card-latency"):
        card_header("Latenza di inferenza",
                    "Millisecondi per una richiesta (sentiment: intero test set"
                    + ("; rete: un suggerimento di amicizia)." if net_local else ")."))
        show_fig(_bench_bar(timed["Latenza (ms)"], timed["Etichetta"], "ms", 1), "fig-latency")

    n1, n2 = st.columns([2, 3], gap="medium")
    with n1, st.container(border=True, key="card-net"):
        _network_card(ctx.net_m)
    with n2, st.container(border=True, key="card-influencers"):
        _influencers_card(ctx)
    with st.container(border=True, key="card-summary"):
        _summary_card(ctx.svd_m, ctx.dl_m)
