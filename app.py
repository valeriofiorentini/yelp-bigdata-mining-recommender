import streamlit as st

from dashboard.app_state import build_context
from dashboard.selection_filters import apply_filters
from dashboard.tabs import analisi, benchmark, mappa, raccomandazioni, sentiment
from dashboard.ui import page_header, sidebar
from dashboard.ui.components import inject_css

TABS = [
    ":material/bar_chart: Analisi",
    ":material/map: Mappa",
    ":material/forum: Sentiment",
    ":material/recommend: Raccomandazioni",
    ":material/speed: Benchmark",
]


def main() -> None:
    """yelp ai suite: dashboard sui dati e sui modelli dei notebook 01-05. avvio: uv run streamlit run app.py"""
    st.set_page_config(page_title="Yelp AI Suite", page_icon=":material/restaurant:", layout="wide",
                       initial_sidebar_state="auto")
    inject_css()
    ctx = build_context()
    ctx.filters = sidebar.render(ctx)
    ctx.sel = apply_filters(ctx.df, ctx.filters)
    page_header.render(ctx)
    tab_eda, tab_map, tab_nlp, tab_rec, tab_bench = st.tabs(TABS)
    with tab_map:
        mappa.render(ctx)
    with tab_eda:
        analisi.render(ctx)
    with tab_nlp:
        sentiment.render(ctx)
    with tab_rec:
        raccomandazioni.render(ctx)
    with tab_bench:
        benchmark.render(ctx)


main()
