import numpy as np
import pandas as pd
import streamlit as st

from dashboard.ui.components import rank_list
from dashboard.ui.italian_format import esc, fmt_dec, fmt_int, plural


def user_name(users: pd.DataFrame, user_ids: np.ndarray, u: int) -> str:
    """nome di battesimo su yelp, o un codice abbreviato se il profilo non c'è."""
    name = users.at[u, "name"] if "fans" in users.columns else None
    return str(name) if isinstance(name, str) and name.strip() else f"Utente {user_ids[u][:8]}…"


def _badges(users: pd.DataFrame, urow: pd.Series, has_prof: bool) -> list[str]:
    """etichette dell'utente: influencer della rete del notebook 02 e top 1% o 10% per fan."""
    badges = []
    fan_tip = f"Per numero di fan su Yelp, tra i {fmt_int(len(users))} utenti del modello"
    if urow["sna"]:
        badges.append('<span class="badge-hot" title="Tra i 10 utenti con la degree centrality più '
                      'alta nel grafo di amicizie del Notebook 02">Influencer della rete '
                      '(Notebook 02)</span>')
    if has_prof and pd.notna(urow.get("fans_pct")) and urow["fans_pct"] >= 0.99:
        badges.append(f'<span class="badge-hot" title="{fan_tip}">Top 1% per fan</span>')
    elif has_prof and pd.notna(urow.get("fans_pct")) and urow["fans_pct"] >= 0.9:
        badges.append(f'<span class="badge-soft" title="{fan_tip}">Top 10% per fan</span>')
    return badges


def _stats(urow: pd.Series, has_prof: bool) -> list[str]:
    """anzianità, recensioni, fan, amici e voti «utile» dal profilo yelp."""
    stats = []
    if has_prof and pd.notna(urow.get("fans")):
        if pd.notna(urow.get("since_year")):
            stats.append(f"su Yelp dal {int(urow['since_year'])}")
        stats += [plural(urow["review_count"], "recensione", "recensioni") + " in tutto",
                  f"{fmt_int(urow['fans'])} fan", plural(urow["n_friends"], "amico", "amici"),
                  plural(urow["useful"], "voto «utile»", "voti «utile»")]
    return stats


def _favourites(df: pd.DataFrame, uh: pd.DataFrame) -> str:
    """i 5 locali votati meglio dall'utente; più voti allo stesso locale diventano la loro media."""
    fav = (uh[uh["row"] >= 0].groupby("row", as_index=False)["stars"].mean()
           .assign(rc=lambda t: df["review_count"].to_numpy()[t["row"]]))
    fav = fav.sort_values(["stars", "rc"], ascending=False).head(5)
    items = []
    for _, h in fav.iterrows():
        b_row = df.loc[int(h["row"])]
        meta = (f'voto dell\'utente <span class="star">★ {fmt_dec(h["stars"], 0 if h["stars"] % 1 == 0 else 1)}</span>'
                f' · {esc(b_row["city"])}')
        items.append((b_row["name"], meta, b_row["categories"]))
    return rank_list(items)


def render(df: pd.DataFrame, users: pd.DataFrame, user_ids: np.ndarray, u_sel: int,
           uh: pd.DataFrame, home: str) -> None:
    """scheda dell'utente: nome, statistiche, etichette, nicchia e locali preferiti."""
    has_prof = "fans" in users.columns
    urow = users.loc[u_sel]
    badges = _badges(users, urow, has_prof)
    stats = _stats(urow, has_prof)
    niche = urow["niche"]
    niche_html = ("".join(f'<span class="chip">{esc(c)}</span>' for c in niche) if niche
                  else '<span class="profile-stats">gusti vari, nessuna categoria prevalente</span>')
    st.markdown(
        f'<div class="profile-name">{esc(user_name(users, user_ids, u_sel))}'
        f'<span class="profile-id">{esc(user_ids[u_sel])}</span></div>'
        f'<div class="profile-stats">{fmt_int(len(uh))} valutazioni nel modello, voto medio '
        f'{fmt_dec(uh["stars"].mean(), 2)} ★, soprattutto a {esc(home)}.</div>'
        + (f'<div class="profile-badges">{"".join(badges)}</div>' if badges else "")
        + (f'<div class="profile-stats">{" · ".join(stats)}</div>' if stats else "")
        + '<div class="profile-label" title="Categorie che recensisce molto più spesso degli altri '
          'utenti del modello">Nicchia</div>' + f"<div>{niche_html}</div>"
        + '<div class="profile-label">Locali preferiti</div>',
        unsafe_allow_html=True,
    )
    st.markdown(_favourites(df, uh), unsafe_allow_html=True)
