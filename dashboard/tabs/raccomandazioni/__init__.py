import streamlit as st

from dashboard.app_state import Ctx
from dashboard.constants import NO_RESULTS
from dashboard.tabs.raccomandazioni import knn, neural_cf, svd
from dashboard.tabs.raccomandazioni.scelta_locale import (
    choose_reference,
    show_reference,
)


def render(ctx: Ctx) -> None:
    """tab raccomandazioni: un locale di riferimento e tre modelli a confronto."""
    if ctx.sel.empty:
        st.info(NO_RESULTS, icon=":material/search_off:")
        return
    choice = choose_reference(ctx)
    show_reference(ctx.df, choice.ref)
    t_knn, t_svd, t_dl = st.tabs(["Content-based (KNN)", "Fattori latenti (SVD)", "Neural CF (Keras)"])
    with t_knn, st.container(border=True, key="card-knn"):
        knn.render(ctx, choice)
    with t_svd, st.container(border=True, key="card-svd"):
        svd.render(ctx, choice)
    with t_dl, st.container(border=True, key="card-dl"):
        neural_cf.render(ctx, choice)
