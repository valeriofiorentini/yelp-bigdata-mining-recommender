import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.app_state import Ctx
from dashboard.constants import GENERIC_CATS, NO_RESULTS, PRICE_LABELS
from dashboard.ui.colors import INK, YELP_RED
from dashboard.ui.components import (
    bar_width,
    card_header,
    download_csv,
    show_fig,
    style_fig,
)
from dashboard.ui.italian_format import fmt_dec, fmt_int, price_text


def _rating_fig(sel: pd.DataFrame, levels: np.ndarray) -> tuple[go.Figure, pd.Series, pd.Series]:
    """istogramma dei locali per livello di stelle."""
    dist = sel["stars"].value_counts().reindex(levels, fill_value=0)
    share = dist / dist.sum() * 100
    fig = go.Figure(go.Bar(
        x=[fmt_dec(s) for s in levels], y=dist.values, customdata=share.values,
        width=bar_width(len(levels)), marker=dict(color=YELP_RED, cornerradius=4),
        hovertemplate="★ %{x}<br>%{y:,} locali (%{customdata:.1f}%)<extra></extra>",
    ))
    style_fig(fig, xtitle="Rating (stelle)", ytitle="Locali")
    return fig, dist, share


def _categories_fig(sel: pd.DataFrame) -> tuple[go.Figure, pd.DataFrame]:
    """le 10 categorie più frequenti, con il rating medio nel tooltip."""
    cats = sel[["categories", "stars"]].assign(cat=sel["categories"].str.split(",")).explode("cat")
    cats["cat"] = cats["cat"].str.strip()
    cats = cats[cats["cat"].ne("") & ~cats["cat"].isin(GENERIC_CATS)]
    top_cats = (cats.groupby("cat").agg(n=("stars", "size"), avg=("stars", "mean"))
                .nlargest(10, "n").sort_values("n"))
    fig = go.Figure(go.Bar(
        x=top_cats["n"], y=top_cats.index, orientation="h", customdata=top_cats["avg"],
        marker=dict(color=YELP_RED, cornerradius=4),
        text=[fmt_int(v) for v in top_cats["n"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK, size=12),
        hovertemplate="<b>%{y}</b><br>%{x:,} locali · rating medio %{customdata:.2f}<extra></extra>",
    ))
    style_fig(fig, height=340, horizontal=True, xtitle="Locali").update_layout(
        bargap=0.35, margin=dict(l=4, r=40, t=10, b=4))
    if len(top_cats):
        fig.update_xaxes(range=[0, top_cats["n"].max() * 1.15])
    return fig, top_cats


def _price_fig(sel: pd.DataFrame) -> tuple[go.Figure, pd.DataFrame]:
    """rating medio per fascia di prezzo."""
    by_price = (sel.dropna(subset=["price"]).groupby("price")
                .agg(n=("stars", "size"), avg=("stars", "mean")).reindex([1, 2, 3, 4]).dropna())
    fig = go.Figure(go.Bar(
        x=[PRICE_LABELS[int(p)] for p in by_price.index], y=by_price["avg"], customdata=by_price["n"],
        width=bar_width(len(by_price)), marker=dict(color=YELP_RED, cornerradius=4),
        text=[fmt_dec(v, 2) for v in by_price["avg"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK, size=12),
        hovertemplate="%{x}<br>Rating medio %{y:.2f} su %{customdata:,} locali<extra></extra>",
    ))
    style_fig(fig, xtitle="Fascia di prezzo", ytitle="Rating medio")
    fig.update_yaxes(range=[0, 5.4], dtick=1)
    return fig, by_price


def _popularity_fig(sel: pd.DataFrame, levels: np.ndarray) -> go.Figure:
    """box plot del numero di recensioni per livello di rating, in scala logaritmica."""
    box_levels = [fmt_dec(s) for s in levels if (sel["stars"] == s).any()]
    fig = go.Figure(go.Box(
        x=sel["stars"].map(fmt_dec), y=sel["review_count"].clip(lower=1),
        marker_color=YELP_RED, fillcolor="rgba(211,35,35,0.10)", line=dict(width=1.5),
        boxpoints=False, name="Recensioni",
    ))
    style_fig(fig, xtitle="Rating (stelle)", ytitle="Recensioni (scala log)")
    fig.update_xaxes(categoryorder="array", categoryarray=box_levels)
    fig.update_yaxes(type="log", dtick=1, tickformat=",d")
    return fig


def _data_tables(levels, dist, share, top_cats, by_price) -> None:
    """i dati dei grafici in tabella, ognuno scaricabile in csv."""
    data_tables = [
        ("rating", pd.DataFrame({"Rating": levels, "Locali": dist.values, "Quota %": share.round(1).values})),
        ("categorie", top_cats.sort_values("n", ascending=False).reset_index()
         .rename(columns={"cat": "Categoria", "n": "Locali", "avg": "Rating medio"})
         .round({"Rating medio": 2})),
        ("prezzo", by_price.reset_index().assign(price=lambda d: d["price"].map(price_text))
         .rename(columns={"price": "Prezzo", "n": "Locali", "avg": "Rating medio"})
         .round({"Rating medio": 2})),
    ]
    for col, (name, frame) in zip(st.columns(3, gap="medium"), data_tables):
        with col:
            st.dataframe(frame, hide_index=True, width="stretch")
            download_csv(frame, f"yelp_{name}.csv", key=f"csv-{name}")


def render(ctx: Ctx) -> None:
    """tab analisi: quattro grafici sulla selezione e i loro dati."""
    sel, city = ctx.sel, ctx.filters.city
    if sel.empty:
        st.info(NO_RESULTS, icon=":material/search_off:")
        return
    levels = np.arange(ctx.filters.min_stars, 5.01, 0.5)
    fig_dist, dist, share = _rating_fig(sel, levels)
    fig_cats, top_cats = _categories_fig(sel)
    fig_price, by_price = _price_fig(sel)
    fig_box = _popularity_fig(sel, levels)

    row1 = st.columns(2, gap="medium")
    row2 = st.columns(2, gap="medium")
    with row1[0], st.container(border=True, key="card-dist"):
        card_header("Distribuzione del rating", f"Numero di locali per livello di stelle a {city}.")
        show_fig(fig_dist, "fig-dist")
    with row1[1], st.container(border=True, key="card-cats"):
        card_header("Categorie più diffuse", "Le 10 categorie Yelp più frequenti (escluse «Restaurants» e «Food»).")
        show_fig(fig_cats, "fig-cats")
    with row2[0], st.container(border=True, key="card-price"):
        n_na = int(sel["price"].isna().sum())
        card_header("Rating medio per fascia di prezzo",
                    f"Esclusi {fmt_int(n_na)} locali senza fascia di prezzo." if n_na else
                    "Media delle stelle per fascia RestaurantsPriceRange2.")
        if by_price.empty:
            st.info("Nessun locale della selezione ha una fascia di prezzo.")
        else:
            show_fig(fig_price, "fig-price")
    with row2[1], st.container(border=True, key="card-box"):
        card_header("Popolarità per livello di rating",
                    "Distribuzione del numero di recensioni: la linea nella scatola è la mediana.")
        show_fig(fig_box, "fig-box")

    with st.expander("Dati dei grafici", icon=":material/table:"):
        _data_tables(levels, dist, share, top_cats, by_price)
