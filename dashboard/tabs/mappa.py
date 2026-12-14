import pandas as pd
import streamlit as st

from dashboard.app_state import Ctx
from dashboard.constants import NO_RESULTS
from dashboard.ui.components import card_header, download_csv, rank_list
from dashboard.ui.italian_format import fmt_dec, fmt_int, price_text
from dashboard.ui.leaflet_map import map_html

MAP_HEIGHT = 520


def _map_card(sel: pd.DataFrame, city: str) -> None:
    """mappa leaflet dei locali selezionati."""
    card_header(f"Mappa dei locali a {city}",
                "Colore = rating. Passa sopra un punto per i dettagli; trascina e usa la rotella per lo zoom.")
    page = map_html(sel.sort_values("stars"), MAP_HEIGHT)
    if page is None:
        st.warning("File di Leaflet non trovati in dashboard/assets/vendor/leaflet: la mappa non è disponibile.")
    else:
        st.iframe(page, height=MAP_HEIGHT + 4)


def _top_card(sel: pd.DataFrame, cat_mean: float) -> None:
    """gli 8 locali con il rating ponderato più alto: le stelle pesano di più con tante recensioni."""
    card_header("Locali più apprezzati",
                "Rating ponderato: le stelle contano di più quando le recensioni sono tante.")
    prior = 25
    weighted = (sel["stars"] * sel["review_count"] + cat_mean * prior) / (sel["review_count"] + prior)
    top = sel.assign(_score=weighted).nlargest(8, "_score")
    items = []
    for _, r in top.iterrows():
        price = f" · {'&#36;' * int(r['price'])}" if pd.notna(r["price"]) else ""
        meta = (f'<span class="star">★ {fmt_dec(r["stars"])}</span>'
                f' · {fmt_int(r["review_count"])} recensioni{price}')
        items.append((r["name"], meta, r["categories"]))
    st.markdown(rank_list(items), unsafe_allow_html=True)


def _table(sel: pd.DataFrame) -> None:
    """tabella completa dei locali selezionati, scaricabile in csv."""
    table = sel.sort_values(["stars", "review_count"], ascending=False)
    sel_table = pd.DataFrame({
        "Locale": table["name"], "Indirizzo": table["address"], "Città": table["city"],
        "CAP": table["postal_code"], "Rating": table["stars"], "Recensioni": table["review_count"],
        "Prezzo": table["price"].map(price_text), "Categorie": table["categories"],
        "Latitudine": table["latitude"], "Longitudine": table["longitude"],
    })
    download_csv(sel_table, "yelp_locali_selezionati.csv", key="csv-locali",
                 label=f"Scarica i {fmt_int(len(sel_table))} locali in CSV")
    st.dataframe(
        sel_table.drop(columns=["Città", "Latitudine", "Longitudine"]),
        hide_index=True, width="stretch", height=380,
        column_config={
            "Rating": st.column_config.NumberColumn(format="%.1f ★"),
            "Recensioni": st.column_config.NumberColumn(format="localized"),
        },
    )


def render(ctx: Ctx) -> None:
    """tab mappa: mappa, classifica dei locali e tabella."""
    sel = ctx.sel
    if sel.empty:
        st.info(NO_RESULTS, icon=":material/search_off:")
        return
    col_map, col_top = st.columns([7, 4], gap="medium")
    with col_map, st.container(border=True, key="card-map"):
        _map_card(sel, ctx.filters.city)
    with col_top, st.container(border=True, key="card-top"):
        _top_card(sel, ctx.df["stars"].mean())
    with st.expander(f"Tabella dei {fmt_int(len(sel))} locali selezionati", icon=":material/table:"):
        _table(sel)
