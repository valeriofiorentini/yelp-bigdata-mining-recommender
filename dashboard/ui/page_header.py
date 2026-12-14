import streamlit as st

from dashboard.app_state import Ctx
from dashboard.constants import REVIEWS_IN_DATASET
from dashboard.ui.italian_format import fmt_dec, fmt_int, fmt_pct, fmt_signed


def _title(ctx: Ctx) -> None:
    """titolo, sottotitolo e numeri del dataset."""
    df = ctx.df
    st.markdown('<div class="app-eyebrow">Yelp Academic Dataset · pipeline Notebook 01-05</div>',
                unsafe_allow_html=True)
    st.title("Yelp AI Suite")
    st.markdown(
        '<div class="app-sub">Analisi dei dati, mappa dei locali, sentiment delle recensioni '
        "e raccomandazioni, calcolati sui dati e sui modelli prodotti dai notebook.</div>",
        unsafe_allow_html=True,
    )
    with st.container(horizontal=True, gap="small"):
        st.badge(f"{fmt_int(len(df))} locali", icon=":material/storefront:", color="red")
        st.badge(f"{fmt_int(df['city'].nunique())} città", icon=":material/location_city:", color="gray")
        st.badge(f"{fmt_int(REVIEWS_IN_DATASET)} recensioni", icon=":material/reviews:", color="gray")
        st.badge("5 notebook", icon=":material/book_2:", color="gray")
    if ctx.is_demo:
        st.warning("yelp_businesses.parquet non trovato: la dashboard mostra dati sintetici dimostrativi "
                   "e i modelli non sono disponibili.", icon=":material/warning:")


def _selection(ctx: Ctx) -> None:
    """riassunto dei filtri attivi."""
    f = ctx.filters
    filters_txt = [f"**{f.city}**", f"rating ≥ {fmt_dec(f.min_stars)}"]
    if f.query.strip():
        filters_txt.append(f"ricerca «{f.query.strip()}»")
    if f.prices:
        filters_txt.append("prezzo " + ", ".join("\\$" * p for p in sorted(f.prices)))
    if f.min_reviews:
        filters_txt.append(f"almeno {fmt_int(f.min_reviews)} recensioni")
    st.caption("Selezione: " + " · ".join(filters_txt))


def _kpis(ctx: Ctx) -> None:
    """quattro indicatori della selezione, confrontati con tutti i locali del dataset."""
    df, sel = ctx.df, ctx.sel
    cat_mean = df["stars"].mean()
    cat_median_rc = df["review_count"].median()
    cat_share_hi = (df["stars"] >= 4).mean()
    with st.container(horizontal=True, gap="small", key="kpi-row"):
        st.metric("Locali nella selezione", fmt_int(len(sel)), delta=fmt_pct(len(sel) / len(df)),
                  delta_color="off", delta_arrow="off", delta_description="del totale", border=True,
                  help="Locali che rispettano tutti i filtri della barra laterale.")
        if len(sel):
            m, med, hi = sel["stars"].mean(), sel["review_count"].median(), (sel["stars"] >= 4).mean()
            st.metric("Rating medio", f"{fmt_dec(m, 2)} ★", delta=fmt_signed(m - cat_mean),
                      delta_color="off", delta_arrow="off",
                      delta_description=f"tutti i locali: {fmt_dec(cat_mean, 2)}", border=True,
                      help=f"Media delle stelle Yelp dei locali selezionati (tutti i locali: {fmt_dec(cat_mean, 2)}). "
                           "Il filtro sul rating minimo la alza.")
            st.metric("Recensioni per locale", fmt_int(med), delta=fmt_signed(med - cat_median_rc, 0),
                      delta_color="off", delta_arrow="off",
                      delta_description=f"tutti i locali: {fmt_int(cat_median_rc)}", border=True,
                      help=f"Mediana del numero di recensioni per locale (tutti i locali: {fmt_int(cat_median_rc)}). "
                           "Misura la popolarità.")
            st.metric("Locali da 4 stelle in su", fmt_pct(hi), delta=fmt_signed((hi - cat_share_hi) * 100, 1) + " pt",
                      delta_color="off", delta_arrow="off",
                      delta_description=f"tutti i locali: {fmt_pct(cat_share_hi, 0)}", border=True,
                      help=f"Quota di locali con rating pari o superiore a 4 stelle (tutti i locali: {fmt_pct(cat_share_hi)}).")
        else:
            for label in ["Rating medio", "Recensioni per locale", "Locali da 4 stelle in su"]:
                st.metric(label, "—", border=True)
    if len(sel):
        st.caption(
            f"In grigio sotto ogni valore: la differenza tra la selezione e tutti i {fmt_int(len(df))} locali "
            f"del dataset. Per esempio {fmt_signed(sel['stars'].mean() - cat_mean)} sul rating vuol dire "
            f"{fmt_dec(abs(sel['stars'].mean() - cat_mean), 2)} stelle "
            f"{'sopra' if sel['stars'].mean() >= cat_mean else 'sotto'} la media generale. "
            "Non è una classifica né un andamento nel tempo."
        )


def render(ctx: Ctx) -> None:
    """intestazione della pagina: titolo, filtri attivi e indicatori."""
    _title(ctx)
    _selection(ctx)
    _kpis(ctx)
