from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard.loading.file_paths import ASSETS_DIR
from dashboard.ui.colors import RATING_RAMP
from dashboard.ui.components import rating_color
from dashboard.ui.italian_format import esc, fmt_dec, fmt_int, short_cats

LEAFLET_DIR = ASSETS_DIR / "vendor" / "leaflet"
TEMPLATE = ASSETS_DIR / "map.html"
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"


@st.cache_resource
def _assets() -> tuple[str, str, str] | None:
    """css e js di leaflet (inclusi nel progetto, niente cdn) e la pagina modello della mappa."""
    try:
        return ((LEAFLET_DIR / "leaflet.css").read_text(encoding="utf-8"),
                (LEAFLET_DIR / "leaflet.js").read_text(encoding="utf-8"),
                TEMPLATE.read_text(encoding="utf-8"))
    except OSError:
        return None


def map_html(pts: pd.DataFrame, height: int) -> str | None:
    """pagina html della mappa: un punto su canvas per locale, colorato per rating, con tooltip."""
    assets = _assets()
    if assets is None:
        return None
    css, js, template = assets
    lat, lon = pts["latitude"], pts["longitude"]
    bounds = [[float(lat.quantile(0.02)), float(lon.quantile(0.02))],
              [float(lat.quantile(0.98)), float(lon.quantile(0.98))]]
    data = [
        [round(float(la), 5), round(float(lo), 5), rating_color(st_), esc(n), esc(a), fmt_dec(st_), fmt_int(rc),
         esc(short_cats(c))]
        for la, lo, st_, n, a, rc, c in zip(lat, lon, pts["stars"], pts["name"], pts["address"],
                                            pts["review_count"], pts["categories"])
    ]
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (template.replace("__CSS__", css).replace("__JS__", js)
            .replace("__HEIGHT__", str(height)).replace("__GRADIENT__", ", ".join(RATING_RAMP))
            .replace("__TILES__", TILE_URL).replace("__BOUNDS__", json.dumps(bounds))
            .replace("__DATA__", payload))
