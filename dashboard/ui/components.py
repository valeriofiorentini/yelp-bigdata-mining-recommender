from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui.colors import (
    AXIS,
    FONT,
    GRID,
    INK,
    INK_SOFT,
    PLOTLY_CONFIG,
    RATING_RAMP,
)
from dashboard.ui.italian_format import cat_list, cats_html, esc


def inject_css() -> None:
    """applica lo stile della dashboard (style.css)."""
    css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>\n{css}</style>", unsafe_allow_html=True)


def card_header(title: str, subtitle: str | None = None) -> None:
    """titolo di una card con il sottotitolo grigio opzionale."""
    sub = f'<div class="card-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="card-title">{esc(title)}</div>{sub}', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 320, horizontal: bool = False,
              xtitle: str | None = None, ytitle: str | None = None) -> go.Figure:
    """stile comune dei grafici plotly: sfondo bianco, griglia leggera, etichette come categorie."""
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=16, t=10, b=4),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=FONT, size=13, color=INK),
        separators=",.",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=AXIS, font=dict(family=FONT, size=13, color=INK)),
        showlegend=False,
        bargap=0.4,
    )
    value_axis = dict(gridcolor=GRID, gridwidth=1, zeroline=False, showline=False, ticks="", automargin=True,
                      tickfont=dict(color=INK_SOFT, size=12), title_font=dict(color=INK_SOFT, size=12))
    cat_axis = dict(showgrid=False, zeroline=False, showline=True, linecolor=AXIS, ticks="", automargin=True,
                    tickfont=dict(color=INK, size=12), title_font=dict(color=INK_SOFT, size=12))
    fig.update_xaxes(**(value_axis if horizontal else cat_axis))
    fig.update_yaxes(**(cat_axis if horizontal else value_axis))
    if horizontal:
        fig.update_yaxes(type="category")
    else:
        fig.update_xaxes(type="category")
    if xtitle:
        fig.update_xaxes(title_text=xtitle)
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    return fig


def show_fig(fig: go.Figure, key: str, config: dict | None = None) -> None:
    """mostra un grafico con il solo pulsante per scaricarlo in png."""
    cfg = {**(config or PLOTLY_CONFIG)}
    cfg["toImageButtonOptions"] = {**cfg.get("toImageButtonOptions", {}), "filename": f"yelp_{key}"}
    st.plotly_chart(fig, theme=None, config=cfg, key=key)


def download_csv(frame: pd.DataFrame, filename: str, key: str, label: str = "Scarica CSV") -> None:
    """pulsante per scaricare un csv pronto per excel in italiano (separatore ';', virgola decimale)."""
    data = frame.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
    st.download_button(label, data, file_name=filename, mime="text/csv", key=key, type="tertiary",
                       icon=":material/download:", on_click="ignore")


def bar_width(n: int, plot_px: int = 480, target_px: int = 26) -> float:
    """larghezza delle colonne come frazione della banda, per tenerle sottili (circa 26 px)."""
    return float(np.clip(target_px * max(n, 1) / plot_px, 0.18, 0.6))


def rating_color(stars: float) -> str:
    """colore della scala del rating da 1 a 5 stelle, interpolato tra i passi di RATING_RAMP."""
    t = float(np.clip((stars - 1) / 4, 0, 1)) * (len(RATING_RAMP) - 1)
    i = min(int(t), len(RATING_RAMP) - 2)
    a, b = (np.array([int(h[k:k + 2], 16) for k in (1, 3, 5)]) for h in RATING_RAMP[i:i + 2])
    r, g, bl = np.round(a + (b - a) * (t - i)).astype(int)
    return f"#{r:02x}{g:02x}{bl:02x}"


def rank_list(items: list[tuple[str, str, str]]) -> str:
    """classifica numerata in html: per ogni voce nome, riga di dettagli (già in html) e categorie."""
    rows = "".join(
        f'<li class="rank-item"><span class="rank-n">{rank}</span><div class="rank-body">'
        f'<div class="rank-name">{esc(name)}</div>'
        f'<div class="rank-meta">{meta}</div>'
        f'<div class="rank-cats">{cats_html(cats)}</div></div></li>'
        for rank, (name, meta, cats) in enumerate(items, start=1)
    )
    return f'<ol class="rank-list">{rows}</ol>'


def result_rows(df: pd.DataFrame, idx: list[int], scores: list[float], score_col: str,
                bounds: tuple[float, float] = (0.0, 1.0)) -> pd.DataFrame:
    """tabella dei locali consigliati, con il punteggio del modello nella colonna score_col."""
    sub = df.loc[idx]
    return pd.DataFrame({
        "Locale": sub["name"].values,
        "Città": sub["city"].values,
        "Rating": sub["stars"].values,
        "Recensioni": sub["review_count"].values,
        score_col: np.round(np.clip(scores, *bounds), 4),
        "Categorie": sub["categories"].map(lambda c: ", ".join(cat_list(c))).values,
    })


def results_table(rows: pd.DataFrame, score_col: str, score_help: str, stars: bool = False) -> None:
    """mostra i consigli: il punteggio è una barra da 0 a 1 oppure un voto in stelle."""
    score_cfg = (
        st.column_config.NumberColumn(score_col, help=score_help, format="%.2f ★", width="small") if stars
        else st.column_config.ProgressColumn(score_col, help=score_help, min_value=0.0, max_value=1.0,
                                             format="percent", width="small")
    )
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "Locale": st.column_config.TextColumn(width="medium"),
            "Città": st.column_config.TextColumn(width="small"),
            "Rating": st.column_config.NumberColumn(format="%.1f ★", width="small"),
            "Recensioni": st.column_config.NumberColumn(format="localized", width="small"),
            score_col: score_cfg,
            "Categorie": st.column_config.TextColumn(width="large"),
        },
    )
