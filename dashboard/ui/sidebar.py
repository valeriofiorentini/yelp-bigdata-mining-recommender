import pandas as pd
import streamlit as st

from dashboard.app_state import Ctx
from dashboard.loading.file_paths import ROMA_TRE_LOGO
from dashboard.selection_filters import Filters
from dashboard.ui.italian_format import cat_list, esc, fmt_int


def _brand() -> None:
    """logo e nome della dashboard in cima alla barra laterale."""
    st.markdown(
        '<div class="sb-brand"><div class="sb-logo">Y</div><div>'
        '<div class="sb-title">Yelp AI Suite</div>'
        '<div class="sb-tag">Yelp Academic Dataset</div></div></div>',
        unsafe_allow_html=True,
    )
    st.write("")


def _filter_form(df: pd.DataFrame) -> Filters:
    """filtri globali in un form, così la pagina si aggiorna solo con «applica filtri»."""
    city_counts = df["city"].value_counts()
    cat_freq = pd.Series([c for cs in df["categories"] for c in cat_list(cs)]).value_counts()
    top_cats = cat_freq.head(8)
    with st.form("global_filters", border=False):
        st.markdown("**Filtri**")
        city = st.selectbox(
            "Città",
            city_counts.index.tolist(),
            index=0,
            format_func=lambda c: f"{c} ({fmt_int(city_counts[c])})",
            help="Città ordinate per numero di locali. Puoi scrivere per cercare.",
        )
        min_stars = st.slider("Rating minimo", 1.0, 5.0, 3.5, step=0.5, format="%.1f ★")
        query = st.text_input(
            "Nome o categoria", placeholder="es. " + ", ".join(top_cats.index[:3]),
            help="Cerca nel nome e nelle categorie del locale. Più termini separati da virgola: basta che uno "
                 "corrisponda. Le categorie più frequenti nel dataset, per numero di locali: "
                 + ", ".join(f"{c} ({fmt_int(n)})" for c, n in top_cats.items()) + ".",
        )
        with st.expander("Filtri avanzati", icon=":material/tune:"):
            prices = st.pills(
                "Fascia di prezzo",
                [1, 2, 3, 4],
                selection_mode="multi",
                format_func=lambda p: "\\$" * p,
                help="Attributo RestaurantsPriceRange2 di Yelp. Senza selezione sono inclusi "
                     "anche i locali senza fascia di prezzo.",
            )
            min_reviews = st.slider(
                "Recensioni minime", 0, 500, 0, step=10,
                help="Esclude i locali con poche recensioni, il cui rating è meno affidabile. Metà dei locali "
                     f"del dataset ne ha meno di {fmt_int(df['review_count'].median())}.",
            )
        st.form_submit_button("Applica filtri", type="primary", icon=":material/filter_alt:", width="stretch")
    return Filters(city=city, min_stars=min_stars, query=query, prices=prices, min_reviews=min_reviews)


def _footer(is_demo: bool) -> None:
    """logo di roma tre, autore e fonte dei dati."""
    st.divider()
    if ROMA_TRE_LOGO.exists():
        st.image(str(ROMA_TRE_LOGO), width=170)
    source = "Dati sintetici dimostrativi" if is_demo else "yelp_businesses.parquet (locale)"
    st.markdown(
        '<div class="sb-footer"><strong>Progetto per Sistemi Intelligenti per Internet</strong><br>'
        "Autore: Valerio Fiorentini, matricola 641622<br><br>"
        f"Fonte dati: {esc(source)}</div>",
        unsafe_allow_html=True,
    )


def render(ctx: Ctx) -> Filters:
    """barra laterale: filtri globali e informazioni sul progetto."""
    with st.sidebar:
        _brand()
        filters = _filter_form(ctx.df)
        _footer(ctx.is_demo)
    return filters
