"""
Yelp AI Suite - dashboard Streamlit.

Esplorazione geografica, analisi dei dati, sentiment analysis e raccomandazione
sui locali dello Yelp Academic Dataset, usando dati e modelli prodotti dai
Notebook 01-05.

Avvio:  uv run streamlit run app.py
"""

from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import cf_models as cf

st.set_page_config(
    page_title="Yelp AI Suite",
    page_icon=":material/restaurant:",
    layout="wide",
    initial_sidebar_state="auto",  # aperta su desktop, chiusa su smartphone
)

APP_DIR = Path(__file__).resolve().parent
ROMA_TRE_LOGO = APP_DIR / "assets" / "roma_tre_logo.svg"  # Wikimedia Commons, pubblico dominio

# Recensioni in yelp_reviews.parquet dopo il filtraggio del Notebook 01.
REVIEWS_IN_DATASET = 4_185_052

# --- Palette e stile (verificati con il validatore dataviz) -----------------
YELP_RED = "#D32323"
INK = "#1F2937"
INK_SOFT = "#6B7280"
GRID = "#ECEEF1"
AXIS = "#D1D5DB"
POSITIVE = "#257DE0"  # polo "positivo" della scala divergente blu <-> rosso
NEGATIVE = YELP_RED
RATING_RAMP = ["#F0938A", "#E2564B", "#D32323", "#A11A1A", "#6B1010"]  # da 1 a 5 stelle
FONT = 'Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
# Barra di Plotly ridotta al solo pulsante "Scarica come PNG" (visibile al passaggio del mouse).
PLOTLY_CONFIG = {
    "displayModeBar": "hover", "displaylogo": False, "modeBarButtons": [["toImage"]],
    "toImageButtonOptions": {"format": "png", "scale": 2}, "responsive": True,
}

# Mappa: Leaflet incluso nel progetto (niente CDN) e punti disegnati su canvas
# (niente WebGL). Se le tile di sfondo non si caricano, i punti restano visibili.
LEAFLET_DIR = APP_DIR / "assets" / "vendor" / "leaflet"
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"

GENERIC_CATS = {"Restaurants", "Food"}
PRICE_LABELS = {1: "$ · economico", 2: "$$ · medio", 3: "$$$ · alto", 4: "$$$$ · lusso"}

# Topic LDA del Notebook 03 (topics_summary.csv: 8 parole più probabili per topic).
# Le etichette sono un'interpretazione delle parole chiave.
LDA_TOPICS = [
    ("Esperienza generale", ["place", "like", "ve", "don", "food", "just", "good", "time"]),
    ("Servizio e personale", ["great", "food", "service", "place", "good", "friendly", "amazing", "staff"]),
    ("Pizza, caffè e colazioni", ["pizza", "coffee", "good", "breakfast", "delicious", "cream", "great", "try"]),
    ("Piatti e ingredienti", ["chicken", "good", "ordered", "sauce", "salad", "cheese", "fried", "like"]),
    ("Ordini e tempi di attesa", ["food", "order", "time", "service", "just", "didn", "minutes", "came"]),
]

SAMPLE_REVIEWS = {
    "Positiva": "The pasta was fresh and delicious, and the homemade tiramisu made our night. Exceptional service!",
    "Negativa": "Worst dining experience ever. The food arrived cold after 50 minutes and the waiter was extremely rude.",
    "Mista": "The burgers were good but we waited almost an hour and nobody apologized for the delay.",
}


# --- Formattazione all'italiana ----------------------------------------------
def fmt_int(n: float) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def fmt_dec(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_signed(x: float, d: int = 2) -> str:
    return ("+" if x >= 0 else "-") + fmt_dec(abs(x), d)


def fmt_pct(x: float, d: int = 1) -> str:
    return fmt_dec(x * 100, d) + "%"


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def plural(n: float, one: str, many: str) -> str:
    return f"{fmt_int(n)} {one if int(n) == 1 else many}"


def cat_list(cats: str) -> list[str]:
    return [c.strip() for c in str(cats).split(",") if c.strip() and c.strip() not in GENERIC_CATS]


def short_cats(cats: str, n: int = 3) -> str:
    parts = cat_list(cats)
    return ", ".join(parts[:n]) + ("…" if len(parts) > n else "")


def cats_html(cats: str, n: int = 3) -> str:
    """Le prime n categorie; un clic le mostra tutte, un altro le richiude."""
    parts = cat_list(cats)
    if len(parts) <= n:
        return esc(", ".join(parts))
    return ('<details class="expand"><summary>'
            f'<span class="short">{esc(", ".join(parts[:n]))} <span class="more">+{len(parts) - n}</span></span>'
            f'<span class="full">{esc(", ".join(parts))} <span class="more">meno</span></span>'
            '</summary></details>')


def chips_html(items: list[str], n: int = 12) -> str:
    """Chip delle categorie: le prime n, e «+N altre» si apre con un clic."""
    def chips(xs: list[str]) -> str:
        return "".join(f'<span class="chip">{esc(c)}</span>' for c in xs)
    if len(items) <= n:
        return chips(items)
    return ('<details class="expand"><summary>'
            f'<span class="short">{chips(items[:n])}<span class="chip chip-more">+{len(items) - n} altre</span></span>'
            f'<span class="full">{chips(items)}<span class="chip chip-more">mostra meno</span></span>'
            '</summary></details>')


def price_text(p) -> str:
    return "$" * int(p) if pd.notna(p) else "—"


# --- CSS ------------------------------------------------------------------------
st.markdown(
    """
<style>
/* Chrome di Streamlit: menu, pulsante Deploy e footer nascosti */
#MainMenu, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], footer {
    display: none !important;
}
header[data-testid="stHeader"] { background: transparent; }

.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1480px; }

/* Card: container con bordo e metriche */
[class*="st-key-card"], [data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5E7EB !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04), 0 1px 3px rgba(16, 24, 40, 0.06);
}
[class*="st-key-card"] { padding: 1.1rem 1.2rem 1rem; }
[data-testid="stMetric"] { padding: 0.95rem 1.1rem; }
[data-testid="stMetricLabel"] p { font-weight: 500; color: #4B5563; }

/* Riga KPI responsive: 4 colonne, poi 2, poi 1 */
.st-key-kpi-row { flex-wrap: wrap; }
.st-key-kpi-row > div { flex: 1 1 210px; min-width: 210px; }

/* Titoli delle card */
.card-title { font-weight: 650; font-size: 1.02rem; color: #111827; line-height: 1.3; }
.card-sub { color: #6B7280; font-size: 0.86rem; margin-top: 0.15rem; margin-bottom: 0.35rem; line-height: 1.4; }

/* Header */
.app-eyebrow { color: #D32323; font-weight: 600; font-size: 0.8rem; letter-spacing: 0.08em; text-transform: uppercase; }
.app-sub { color: #4B5563; font-size: 1rem; max-width: 760px; margin-top: -0.4rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
.stTabs [data-baseweb="tab"] p { font-weight: 600; font-size: 0.95rem; }

/* Classifica dei locali */
.rank-list { list-style: none; margin: 0; padding: 0; }
.rank-item { display: flex; gap: 0.75rem; padding: 0.7rem 0; border-top: 1px solid #F0F1F3; }
.rank-item:first-child { border-top: none; padding-top: 0.2rem; }
.rank-n {
    flex: 0 0 1.7rem; height: 1.7rem; border-radius: 999px; background: #FDECEC; color: #B91C1C;
    font-weight: 700; font-size: 0.8rem; display: flex; align-items: center; justify-content: center;
}
.rank-body { min-width: 0; }
.rank-name { font-weight: 600; color: #111827; line-height: 1.3; overflow-wrap: anywhere; }
.rank-meta { color: #4B5563; font-size: 0.85rem; margin-top: 0.1rem; }
.rank-meta .star { color: #D32323; font-weight: 600; }
.rank-cats { color: #6B7280; font-size: 0.8rem; margin-top: 0.1rem; }

/* Testo espandibile con un clic (categorie, chip) */
details.expand > summary { list-style: none; cursor: pointer; }
details.expand > summary::-webkit-details-marker { display: none; }
details.expand[open] .short, details.expand:not([open]) .full { display: none; }
details.expand .more {
    display: inline-block; margin-left: 0.15rem; padding: 0 0.45rem; border-radius: 999px;
    background: #FDECEC; color: #B91C1C; font-size: 0.72rem; font-weight: 600; line-height: 1.5;
}
.chip-more { background: #FDECEC; color: #B91C1C; border-color: #F8C9C9; font-weight: 600; }

/* Profilo utente (Neural CF) */
.profile-name { font-size: 1.15rem; font-weight: 700; color: #111827; line-height: 1.3; }
.profile-id { color: #9CA3AF; font-size: 0.75rem; font-weight: 500; margin-left: 0.35rem; }
.profile-badges { margin: 0.35rem 0 0.2rem; }
.badge-hot {
    display: inline-block; padding: 0.1rem 0.55rem; margin: 0 0.3rem 0.3rem 0; border-radius: 999px;
    background: #D32323; color: #FFFFFF; font-size: 0.75rem; font-weight: 600;
}
.badge-soft {
    display: inline-block; padding: 0.1rem 0.55rem; margin: 0 0.3rem 0.3rem 0; border-radius: 999px;
    background: #EEF4FD; color: #1D5FB4; font-size: 0.75rem; font-weight: 600;
}
.profile-stats { color: #4B5563; font-size: 0.85rem; margin: 0.25rem 0 0.4rem; }
.profile-label { color: #6B7280; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.04em;
                 text-transform: uppercase; margin: 0.6rem 0 0.25rem; }

/* Chip e griglia dei topic */
.chip {
    display: inline-block; padding: 0.15rem 0.55rem; margin: 0 0.3rem 0.35rem 0; border-radius: 999px;
    background: #F3F4F6; color: #374151; font-size: 0.8rem; border: 1px solid #E5E7EB;
}
.topic-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 0.75rem; }
.topic { border: 1px solid #E5E7EB; border-radius: 10px; padding: 0.8rem 0.9rem; background: #FCFCFD; }
.topic-id { color: #D32323; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }
.topic-name { font-weight: 600; color: #111827; margin: 0.15rem 0 0.5rem; }

/* Matrice di confusione */
.cm { display: grid; grid-template-columns: auto 1fr 1fr; gap: 0.4rem; margin: 0.2rem 0 0.4rem; }
.cm-head { font-size: 0.78rem; color: #6B7280; text-align: center; line-height: 1.25; align-self: end; }
.cm-side { font-size: 0.78rem; color: #6B7280; line-height: 1.25; align-self: center; text-align: right;
           padding-right: 0.15rem; }
.cm-head b, .cm-side b { color: #111827; font-weight: 600; }
.cm-cell { border: 1px solid; border-radius: 10px; padding: 0.55rem 0.4rem; text-align: center; }
.cm-cell.ok { background: #ECFDF3; border-color: #ABEFC6; }
.cm-cell.ko { background: #FEF3F2; border-color: #FECDCA; }
.cm-n { display: block; font-size: 1.3rem; font-weight: 700; color: #111827; font-variant-numeric: tabular-nums; }
.cm-p { display: block; font-size: 0.74rem; line-height: 1.3; }
.cm-cell.ok .cm-p { color: #067647; }
.cm-cell.ko .cm-p { color: #B42318; }

/* Scheda del locale di riferimento */
.ref-name { font-size: 1.15rem; font-weight: 700; color: #111827; }
.ref-meta { color: #4B5563; font-size: 0.9rem; margin: 0.15rem 0 0.5rem; }

/* Footer della sidebar */
.sb-brand { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.2rem; }
.sb-logo {
    width: 2.1rem; height: 2.1rem; border-radius: 8px; background: #D32323; color: #fff;
    display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 1.05rem;
}
.sb-title { font-weight: 700; font-size: 1.1rem; color: #111827; line-height: 1.1; }
.sb-tag { color: #6B7280; font-size: 0.78rem; }
.sb-footer { color: #6B7280; font-size: 0.8rem; line-height: 1.5; }
.sb-footer strong { color: #374151; font-weight: 600; }

@media (max-width: 640px) {
    .block-container { padding: 1.2rem 0.8rem 2rem; }
    [class*="st-key-card"] { padding: 0.9rem 0.85rem 0.8rem; }
    .st-key-kpi-row > div { flex-basis: 100%; }
    [data-testid="stMetric"] { padding: 0.75rem 0.8rem; }
    h1 { font-size: 1.9rem !important; }
}
</style>
""",
    unsafe_allow_html=True,
)


# --- Caricamento dati e modelli ----------------------------------------------
DATA_DIRS = [
    APP_DIR,
    APP_DIR / "yelp_data",
    APP_DIR / "data",
    Path("/content/drive/MyDrive/yelp_data"),
    Path("/content/drive/MyDrive/data"),
]
KEEP_COLS = ["business_id", "name", "address", "city", "state", "postal_code",
             "latitude", "longitude", "stars", "review_count", "categories"]


def _find_data_dir() -> Path | None:
    for p in DATA_DIRS:
        if (p / "yelp_businesses.parquet").exists():
            return p
    return None


def _price_level(attrs) -> int | None:
    if isinstance(attrs, dict):
        v = str(attrs.get("RestaurantsPriceRange2", "")).strip()
        if v in {"1", "2", "3", "4"}:
            return int(v)
    return None


def _demo_catalog() -> pd.DataFrame:
    """Dati sintetici, usati solo se yelp_businesses.parquet non è disponibile."""
    rng = np.random.default_rng(42)
    centers = {
        "Philadelphia": ("PA", 39.9526, -75.1652), "Tampa": ("FL", 27.9506, -82.4572),
        "Indianapolis": ("IN", 39.7684, -86.1581), "Tucson": ("AZ", 32.2226, -110.9747),
        "Nashville": ("TN", 36.1627, -86.7816), "New Orleans": ("LA", 29.9511, -90.0715),
        "Reno": ("NV", 39.5296, -119.8138), "Edmonton": ("AB", 53.5461, -113.4938),
    }
    cats = ["Restaurants, Italian, Pizza", "Food, Bakeries, Coffee & Tea", "Restaurants, Mexican, Bars",
            "Restaurants, Japanese, Sushi Bars", "Restaurants, American (Traditional), Burgers"]
    rows = []
    for i in range(1500):
        city = rng.choice(list(centers))
        state, lat, lon = centers[city]
        cat = rng.choice(cats)
        rows.append({
            "business_id": f"demo_{i:05d}", "name": f"Locale demo {i}", "address": f"{100 + i} Main St",
            "city": city, "state": state, "postal_code": "",
            "latitude": lat + rng.uniform(-0.08, 0.08), "longitude": lon + rng.uniform(-0.08, 0.08),
            "stars": float(rng.choice([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], p=[.05, .08, .15, .25, .27, .15, .05])),
            "review_count": int(rng.integers(5, 900)), "categories": cat,
            "attributes": {"RestaurantsPriceRange2": str(rng.integers(1, 5))},
        })
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner="Caricamento del catalogo Yelp...")
def load_catalog() -> tuple[pd.DataFrame, str | None]:
    data_dir = _find_data_dir()
    raw = pd.read_parquet(data_dir / "yelp_businesses.parquet") if data_dir else _demo_catalog()
    # L'ordine delle righe deve restare quello del parquet: il modello KNN
    # salvato nel Notebook 04 indicizza i locali per posizione.
    raw = raw.reset_index(drop=True)
    df = raw[KEEP_COLS].copy()
    df["price"] = pd.array(
        raw["attributes"].map(_price_level) if "attributes" in raw else [None] * len(raw), dtype="Int64"
    )
    # Nel dataset la stessa città compare con grafie diverse ("Tampa", "TAMPA",
    # "Indianapolis "): si usa per tutte la grafia più frequente.
    city_key = df["city"].fillna("").str.strip().str.casefold()
    canonical = df["city"].fillna("").str.strip().groupby(city_key).agg(lambda s: s.value_counts().index[0])
    df["city"] = city_key.map(canonical)
    df["categories"] = df["categories"].fillna("")
    df["address"] = df["address"].fillna("")
    df["stars"] = df["stars"].astype(float)
    df["review_count"] = df["review_count"].fillna(0).astype(int)
    df["latitude"] = df["latitude"].astype(float)
    df["longitude"] = df["longitude"].astype(float)
    df["search_text"] = (df["name"].fillna("") + " | " + df["categories"]).str.lower()
    return df, (str(data_dir) if data_dir else None)


@st.cache_resource(show_spinner="Caricamento dei modelli...")
def load_models(data_dir: str | None) -> dict:
    out: dict = {"sentiment": None, "tfidf": None, "knn": None, "metrics": {}}
    if data_dir is None:
        return out
    import joblib

    d = Path(data_dir)
    for key, fname in [("sentiment", "sentiment_model.joblib"),
                       ("tfidf", "tfidf_vectorizer.joblib"),
                       ("knn", "content_knn_model.joblib")]:
        if (d / fname).exists():
            try:
                out[key] = joblib.load(d / fname)
            except Exception:
                out[key] = None
    for name in ["sentiment_metrics", "recommender_metrics", "network_metrics"]:
        f = d / f"{name}.json"
        if f.exists():
            try:
                out["metrics"][name] = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                pass
    return out


@st.cache_resource(show_spinner="Calcolo dello spazio latente SVD...")
def latent_space(_features: np.ndarray, n_components: int = 16) -> tuple[np.ndarray, float]:
    """TruncatedSVD sulle feature del modello content-based, vettori normalizzati L2."""
    from sklearn.decomposition import TruncatedSVD

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    z = svd.fit_transform(np.asarray(_features, dtype=float))
    z /= np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-9, None)
    return z, float(svd.explained_variance_ratio_.sum())


@st.cache_resource(show_spinner="Caricamento dei modelli collaborativi...")
def load_cf(data_dir: str | None, _catalog: pd.DataFrame) -> dict:
    """SVD e Neural CF del Notebook 04, con gli indici ricostruiti da yelp_cf_ratings.parquet."""
    d = Path(data_dir) if data_dir else None
    out: dict = {
        "has_ratings": bool(d and (d / cf.RATINGS_FILE).exists()),
        "has_keras": bool(d and (d / cf.KERAS_FILE).exists()),
        "has_svd": bool(d and (d / cf.SVD_FILE).exists()),
        "keras": None, "svd": None, "error": None,
    }
    if not out["has_ratings"]:
        return out
    try:
        ratings = pd.read_parquet(d / cf.RATINGS_FILE)
        idx = cf.index_ratings(ratings)
        catalog_pos = pd.Index(_catalog["business_id"])
        item_rows = catalog_pos.get_indexer(idx["items"])  # riga del catalogo di ogni locale del modello
        hist = pd.DataFrame({"u": idx["u"], "b": idx["b"], "stars": idx["stars"]})
        rows = item_rows[hist["b"].to_numpy()]
        hist["row"] = rows
        hist["city"] = np.where(rows >= 0, _catalog["city"].to_numpy()[np.clip(rows, 0, None)], "")
        home = (hist.groupby(["u", "city"]).size().rename("k").reset_index()
                .sort_values(["u", "k"], ascending=[True, False]).drop_duplicates("u").set_index("u")["city"])
        g = hist.groupby("u")
        users = pd.DataFrame({"n": g.size(), "mean": g["stars"].mean(), "city": home})

        # Nicchia: categorie che l'utente recensisce molto più spesso degli altri utenti del modello
        # (almeno 3 locali e almeno 1,5 volte la frequenza media), al massimo 3 per utente.
        pairs = hist.loc[hist["row"] >= 0, ["u", "row"]].drop_duplicates()
        item_cats = pd.DataFrame(
            [(r, c) for r in pairs["row"].unique() for c in cat_list(_catalog["categories"].iat[r])],
            columns=["row", "cat"],
        )
        uc = pairs.merge(item_cats, on="row")
        cnt = uc.groupby(["u", "cat"]).size().rename("k").reset_index()
        share_all = uc.groupby("cat").size() / len(pairs)
        cnt["lift"] = cnt["k"] / cnt["u"].map(pairs.groupby("u").size()) / cnt["cat"].map(share_all)
        cnt = cnt[(cnt["k"] >= 3) & (cnt["lift"] >= 1.5)].assign(score=lambda t: t["k"] * np.log(t["lift"]))
        niche = (cnt.sort_values(["u", "score"], ascending=[True, False]).groupby("u").head(3)
                 .groupby("u")["cat"].agg(list))
        users["niche"] = [niche.get(u, []) for u in users.index]

        # Influencer della rete sociale (Notebook 02) e profili Yelp, se estratti
        net_file = d / "network_metrics.json"
        net_ids = ({x["user_id"] for x in json.loads(net_file.read_text()).get("top_influencers", [])}
                   if net_file.exists() else set())
        users["sna"] = [idx["users"][u] in net_ids for u in users.index]
        prof_file = d / "yelp_cf_users.parquet"
        if prof_file.exists():
            prof = pd.read_parquet(prof_file).drop_duplicates("user_id").set_index("user_id")
            out["profiles"] = prof
            p = prof.reindex(idx["users"][users.index])
            p.index = users.index
            users = users.join(p)
            users["fans_pct"] = users["fans"].rank(pct=True)
        out.update(
            user_ids=idx["users"], item_rows=item_rows, hist=hist, n_ratings=len(ratings),
            users=users.sort_values(["n", "mean"], ascending=False),
            n_u=len(idx["users"]), n_b=len(idx["items"]),
        )
        if out["has_keras"]:
            w = cf.load_keras_weights(d / cf.KERAS_FILE, out["n_u"], out["n_b"])
            test = cf.test_split(len(ratings))
            rmse, mae = cf.rmse_mae(idx["stars"][test], cf.keras_predict(w, idx["u"][test], idx["b"][test]))
            out["keras"] = {"w": w, "rmse": rmse, "mae": mae, "n_test": len(test)}
        if out["has_svd"]:
            import joblib

            svd = joblib.load(d / cf.SVD_FILE)
            x, svd_rows, svd_cols = cf.utility_matrix(ratings, getattr(svd, "feature_names_in_", None))
            if svd.components_.shape[1] == len(svd_cols):
                out["svd"] = {
                    "z": cf.correlation_space(cf.svd_transform(svd, x)), "rows": catalog_pos.get_indexer(svd_rows),
                    "var": cf.explained_variance_ratio(svd, x), "k": svd.components_.shape[0],
                    "n_users": len(svd_cols),
                }
    except Exception as e:  # file incoerente con i modelli: la dashboard torna alle metriche
        out["error"] = str(e)
        out["keras"] = out["svd"] = None
    return out


df, data_dir = load_catalog()
models = load_models(data_dir)
cf_core = load_cf(data_dir, df)
metrics = models["metrics"]
sent_m = metrics.get("sentiment_metrics", {})
# Matrice di confusione del Notebook 03 (cella 16, esecuzione Colab del 2026-10-05), usata se il json
# non la contiene: righe = voto reale (negativa, positiva), colonne = risposta del modello.
CM_NOTEBOOK = [[1677, 326], [106, 6891]]
# Fascia in cui la probabilità del classificatore è troppo vicina al 50% per parlare di sentiment netto.
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.40, 0.60
rec_m = metrics.get("recommender_metrics", {})
net_m = metrics.get("network_metrics", {})
knn_m = rec_m.get("content_knn", {})
svd_m = rec_m.get("collaborative_svd", {})
dl_m = rec_m.get("collaborative_dl_keras", {})

# I modelli collaborativi si usano live solo se gli indici ricostruiti riproducono
# le metriche del Notebook 04 (stessi utenti e locali, nello stesso ordine).
CF_TOLERANCE = 0.002
_k = cf_core["keras"]
keras_live = _k is not None and all(
    abs(_k[m] - dl_m[m]) < CF_TOLERANCE for m in ("rmse", "mae") if m in dl_m)
_s = cf_core["svd"]
svd_live = _s is not None and (
    "explained_variance" not in svd_m or abs(_s["var"] - svd_m["explained_variance"]) < CF_TOLERANCE)
IS_DEMO = data_dir is None


# --- Helper di layout -----------------------------------------------------------
def card_header(title: str, subtitle: str | None = None) -> None:
    sub = f'<div class="card-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="card-title">{esc(title)}</div>{sub}', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 320, horizontal: bool = False,
              xtitle: str | None = None, ytitle: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=16, t=10, b=4),
        paper_bgcolor="#FFFFFF",  # come le card: il PNG esportato non ha sfondo trasparente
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
    # Etichette come "3,5" vanno trattate come categorie, non come numeri.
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
    cfg = {**(config or PLOTLY_CONFIG)}
    cfg["toImageButtonOptions"] = {**cfg.get("toImageButtonOptions", {}), "filename": f"yelp_{key}"}
    st.plotly_chart(fig, theme=None, config=cfg, key=key)


def download_csv(frame: pd.DataFrame, filename: str, key: str, label: str = "Scarica CSV") -> None:
    """CSV pronto per Excel in italiano: separatore ';', virgola decimale, UTF-8 con BOM."""
    data = frame.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
    st.download_button(label, data, file_name=filename, mime="text/csv", key=key, type="tertiary",
                       icon=":material/download:", on_click="ignore")


def bar_width(n: int, plot_px: int = 480, target_px: int = 26) -> float:
    """Larghezza delle colonne (frazione della banda) per tenerle sottili, circa 26px."""
    return float(np.clip(target_px * max(n, 1) / plot_px, 0.18, 0.6))


def rating_color(stars: float) -> str:
    """Colore della scala del rating (1-5 stelle), interpolato tra i passi di RATING_RAMP."""
    t = float(np.clip((stars - 1) / 4, 0, 1)) * (len(RATING_RAMP) - 1)
    i = min(int(t), len(RATING_RAMP) - 2)
    a, b = (np.array([int(h[k:k + 2], 16) for k in (1, 3, 5)]) for h in RATING_RAMP[i:i + 2])
    r, g, bl = np.round(a + (b - a) * (t - i)).astype(int)
    return f"#{r:02x}{g:02x}{bl:02x}"


@st.cache_resource
def leaflet_assets() -> tuple[str, str] | None:
    try:
        return ((LEAFLET_DIR / "leaflet.css").read_text(encoding="utf-8"),
                (LEAFLET_DIR / "leaflet.js").read_text(encoding="utf-8"))
    except OSError:
        return None


MAP_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>__CSS__</style>
<style>
html, body { margin: 0; padding: 0; background: transparent;
  font-family: Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
#map { height: __HEIGHT__px; width: 100%; border-radius: 10px; background: #EEF0F2; overflow: hidden; }
.leaflet-tile-pane { filter: grayscale(1) contrast(0.92) brightness(1.04); }
.leaflet-tooltip { font-family: inherit; font-size: 12.5px; color: #1F2937; line-height: 1.45;
  border: 1px solid #D1D5DB; border-radius: 8px; padding: 8px 10px; box-shadow: 0 4px 12px rgba(16,24,40,.12); }
.tt-sub { color: #6B7280; }
.legend { background: rgba(255,255,255,.92); padding: 8px 10px; border-radius: 8px; border: 1px solid #E5E7EB;
  font-size: 11.5px; color: #4B5563; line-height: 1.2; }
.legend .bar { width: 120px; height: 8px; border-radius: 4px; margin: 5px 0 3px;
  background: linear-gradient(to right, __GRADIENT__); }
.legend .ticks { display: flex; justify-content: space-between; }
</style></head>
<body><div id="map"></div>
<script>__JS__</script>
<script>
const pts = __DATA__;
const map = L.map("map", { preferCanvas: true, zoomSnap: 0.25, dragging: !L.Browser.mobile });
L.tileLayer("__TILES__", { maxZoom: 19, attribution: "&copy; OpenStreetMap" }).addTo(map);
const renderer = L.canvas({ padding: 0.5, tolerance: 4 });
for (const p of pts) {
  L.circleMarker([p[0], p[1]], { renderer, radius: 5, color: "#FFFFFF", weight: 1, fillColor: p[2], fillOpacity: 0.9 })
    .bindTooltip(`<b>${p[3]}</b><br><span class="tt-sub">${p[4]}</span><br>&#9733; ${p[5]} &middot; ${p[6]} recensioni`
                 + (p[7] ? `<br><span class="tt-sub">${p[7]}</span>` : ""), { direction: "top", offset: [0, -4] })
    .addTo(map);
}
// La tab può essere nascosta quando l'iframe viene creato (larghezza 0):
// il centraggio si rifà appena la mappa diventa visibile.
const bounds = L.latLngBounds(__BOUNDS__);
const el = document.getElementById("map");
const fit = () => { map.invalidateSize(); map.fitBounds(bounds, { padding: [24, 24], maxZoom: 15 }); };
map.setView(bounds.getCenter(), 11);
let lastWidth = el.clientWidth;
if (lastWidth > 0) fit();
new ResizeObserver(() => {
  const w = el.clientWidth;
  if (w > 0 && lastWidth === 0) fit(); else map.invalidateSize();
  lastWidth = w;
}).observe(el);
const legend = L.control({ position: "bottomright" });
legend.onAdd = () => {
  const d = L.DomUtil.create("div", "legend");
  d.innerHTML = '<b>Rating</b><div class="bar"></div><div class="ticks">'
    + [1, 2, 3, 4, 5].map(v => `<span>${v}</span>`).join("") + "</div>";
  return d;
};
legend.addTo(map);
</script></body></html>"""


def leaflet_map_html(pts: pd.DataFrame, height: int) -> str | None:
    assets = leaflet_assets()
    if assets is None:
        return None
    css, js = assets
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
    return (MAP_TEMPLATE.replace("__CSS__", css).replace("__JS__", js)
            .replace("__HEIGHT__", str(height)).replace("__GRADIENT__", ", ".join(RATING_RAMP))
            .replace("__TILES__", TILE_URL).replace("__BOUNDS__", json.dumps(bounds))
            .replace("__DATA__", payload))


def results_table(rows: pd.DataFrame, score_col: str, score_help: str, stars: bool = False) -> None:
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


def to_result_rows(idx: list[int], scores: list[float], score_col: str,
                   bounds: tuple[float, float] = (0.0, 1.0)) -> pd.DataFrame:
    sub = df.loc[idx]
    return pd.DataFrame({
        "Locale": sub["name"].values,
        "Città": sub["city"].values,
        "Rating": sub["stars"].values,
        "Recensioni": sub["review_count"].values,
        score_col: np.round(np.clip(scores, *bounds), 4),
        "Categorie": sub["categories"].map(lambda c: ", ".join(cat_list(c))).values,
    })


# --- Sidebar: filtri globali ----------------------------------------------------
city_counts = df["city"].value_counts()

with st.sidebar:
    st.markdown(
        '<div class="sb-brand"><div class="sb-logo">Y</div><div>'
        '<div class="sb-title">Yelp AI Suite</div>'
        '<div class="sb-tag">Yelp Academic Dataset</div></div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    # categorie più frequenti nel dataset (senza le generiche Restaurants e Food): esempi per la ricerca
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

    st.divider()
    if ROMA_TRE_LOGO.exists():
        st.image(str(ROMA_TRE_LOGO), width=170)
    source = "Dati sintetici dimostrativi" if IS_DEMO else "yelp_businesses.parquet (locale)"
    st.markdown(
        '<div class="sb-footer"><strong>Progetto per Sistemi Intelligenti per Internet</strong><br>'
        "Autore: Valerio Fiorentini, matricola 641622<br><br>"
        f"Fonte dati: {esc(source)}</div>",
        unsafe_allow_html=True,
    )


def apply_filters() -> pd.DataFrame:
    sub = df[(df["city"] == city) & (df["stars"] >= min_stars) & (df["review_count"] >= min_reviews)]
    terms = [t.strip().lower() for t in query.split(",") if t.strip()]
    if terms:
        hit = np.zeros(len(sub), dtype=bool)
        for t in terms:
            hit |= sub["search_text"].str.contains(t, regex=False).to_numpy()
        sub = sub[hit]
    if prices:
        sub = sub[sub["price"].isin(prices)]
    return sub


sel = apply_filters()


# --- Header e KPI ---------------------------------------------------------------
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

if IS_DEMO:
    st.warning("yelp_businesses.parquet non trovato: la dashboard mostra dati sintetici dimostrativi "
               "e i modelli non sono disponibili.", icon=":material/warning:")

filters_txt = [f"**{city}**", f"rating ≥ {fmt_dec(min_stars)}"]
if query.strip():
    filters_txt.append(f"ricerca «{query.strip()}»")
if prices:
    filters_txt.append("prezzo " + ", ".join("\\$" * p for p in sorted(prices)))
if min_reviews:
    filters_txt.append(f"almeno {fmt_int(min_reviews)} recensioni")
st.caption("Selezione: " + " · ".join(filters_txt))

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

tab_eda, tab_map, tab_nlp, tab_rec, tab_bench = st.tabs([
    ":material/bar_chart: Analisi",
    ":material/map: Mappa",
    ":material/forum: Sentiment",
    ":material/recommend: Raccomandazioni",
    ":material/speed: Benchmark",
])

NO_RESULTS = "Nessun locale corrisponde ai filtri. Allarga la ricerca dalla barra laterale."


# --- Tab: mappa -------------------------------------------------------------------
with tab_map:
    if sel.empty:
        st.info(NO_RESULTS, icon=":material/search_off:")
    else:
        col_map, col_top = st.columns([7, 4], gap="medium")
        with col_map, st.container(border=True, key="card-map"):
            card_header(f"Mappa dei locali a {city}",
                        "Colore = rating. Passa sopra un punto per i dettagli; trascina e usa la rotella per lo zoom.")
            map_h = 520
            map_html = leaflet_map_html(sel.sort_values("stars"), map_h)
            if map_html is None:
                st.warning("File di Leaflet non trovati in assets/vendor/leaflet: la mappa non è disponibile.")
            else:
                components.html(map_html, height=map_h + 4)

        with col_top, st.container(border=True, key="card-top"):
            card_header("Locali più apprezzati",
                        "Rating ponderato: le stelle contano di più quando le recensioni sono tante.")
            prior = 25
            weighted = (sel["stars"] * sel["review_count"] + cat_mean * prior) / (sel["review_count"] + prior)
            top = sel.assign(_score=weighted).nlargest(8, "_score")
            items = []
            for rank, (_, r) in enumerate(top.iterrows(), start=1):
                price = f" · {'&#36;' * int(r['price'])}" if pd.notna(r["price"]) else ""
                items.append(
                    f'<li class="rank-item"><span class="rank-n">{rank}</span><div class="rank-body">'
                    f'<div class="rank-name">{esc(r["name"])}</div>'
                    f'<div class="rank-meta"><span class="star">★ {fmt_dec(r["stars"])}</span>'
                    f' · {fmt_int(r["review_count"])} recensioni{price}</div>'
                    f'<div class="rank-cats">{cats_html(r["categories"])}</div></div></li>'
                )
            st.markdown(f'<ol class="rank-list">{"".join(items)}</ol>', unsafe_allow_html=True)

        with st.expander(f"Tabella dei {fmt_int(len(sel))} locali selezionati", icon=":material/table:"):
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


# --- Tab: analisi ---------------------------------------------------------------
with tab_eda:
    if sel.empty:
        st.info(NO_RESULTS, icon=":material/search_off:")
    else:
        # 1) distribuzione del rating
        levels = np.arange(min_stars, 5.01, 0.5)
        dist = sel["stars"].value_counts().reindex(levels, fill_value=0)
        share = dist / dist.sum() * 100
        fig_dist = go.Figure(go.Bar(
            x=[fmt_dec(s) for s in levels], y=dist.values, customdata=share.values,
            width=bar_width(len(levels)), marker=dict(color=YELP_RED, cornerradius=4),
            hovertemplate="★ %{x}<br>%{y:,} locali (%{customdata:.1f}%)<extra></extra>",
        ))
        style_fig(fig_dist, xtitle="Rating (stelle)", ytitle="Locali")

        # 2) categorie più frequenti
        cats = sel[["categories", "stars"]].assign(cat=sel["categories"].str.split(",")).explode("cat")
        cats["cat"] = cats["cat"].str.strip()
        cats = cats[cats["cat"].ne("") & ~cats["cat"].isin(GENERIC_CATS)]
        top_cats = (cats.groupby("cat").agg(n=("stars", "size"), avg=("stars", "mean"))
                    .nlargest(10, "n").sort_values("n"))
        fig_cats = go.Figure(go.Bar(
            x=top_cats["n"], y=top_cats.index, orientation="h", customdata=top_cats["avg"],
            marker=dict(color=YELP_RED, cornerradius=4),
            text=[fmt_int(v) for v in top_cats["n"]], textposition="outside", cliponaxis=False,
            textfont=dict(color=INK, size=12),
            hovertemplate="<b>%{y}</b><br>%{x:,} locali · rating medio %{customdata:.2f}<extra></extra>",
        ))
        style_fig(fig_cats, height=340, horizontal=True, xtitle="Locali").update_layout(
            bargap=0.35, margin=dict(l=4, r=40, t=10, b=4))
        if len(top_cats):
            fig_cats.update_xaxes(range=[0, top_cats["n"].max() * 1.15])

        # 3) rating medio per fascia di prezzo
        by_price = (sel.dropna(subset=["price"]).groupby("price")
                    .agg(n=("stars", "size"), avg=("stars", "mean")).reindex([1, 2, 3, 4]).dropna())
        fig_price = go.Figure(go.Bar(
            x=[PRICE_LABELS[int(p)] for p in by_price.index], y=by_price["avg"], customdata=by_price["n"],
            width=bar_width(len(by_price)), marker=dict(color=YELP_RED, cornerradius=4),
            text=[fmt_dec(v, 2) for v in by_price["avg"]], textposition="outside", cliponaxis=False,
            textfont=dict(color=INK, size=12),
            hovertemplate="%{x}<br>Rating medio %{y:.2f} su %{customdata:,} locali<extra></extra>",
        ))
        style_fig(fig_price, xtitle="Fascia di prezzo", ytitle="Rating medio")
        fig_price.update_yaxes(range=[0, 5.4], dtick=1)

        # 4) popolarità per livello di rating
        box_levels = [fmt_dec(s) for s in levels if (sel["stars"] == s).any()]
        fig_box = go.Figure(go.Box(
            x=sel["stars"].map(fmt_dec), y=sel["review_count"].clip(lower=1),
            marker_color=YELP_RED, fillcolor="rgba(211,35,35,0.10)", line=dict(width=1.5),
            boxpoints=False, name="Recensioni",
        ))
        style_fig(fig_box, xtitle="Rating (stelle)", ytitle="Recensioni (scala log)")
        fig_box.update_xaxes(categoryorder="array", categoryarray=box_levels)
        fig_box.update_yaxes(type="log", dtick=1, tickformat=",d")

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


# --- Tab: sentiment ---------------------------------------------------------------
def clean_text(text: str) -> str:
    """Stessa pulizia del Notebook 03 (clean_text_simple)."""
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def analyze_sentiment(text: str) -> dict:
    clf, vec = models["sentiment"], models["tfidf"]
    cleaned = clean_text(text)
    if clf is None or vec is None:
        pos = {"delicious", "great", "fresh", "exceptional", "loved", "amazing", "friendly", "best", "good"}
        neg = {"worst", "cold", "rude", "slow", "horrible", "bad", "terrible", "waited", "disgusting"}
        toks = set(cleaned.split())
        p, n = len(toks & pos), len(toks & neg)
        return {"prob": (p + 1) / (p + n + 2), "terms": pd.DataFrame(), "model": False}
    x = vec.transform([cleaned])
    prob = float(clf.predict_proba(x)[0][list(clf.classes_).index(1)])
    coo = x.tocoo()
    names = vec.get_feature_names_out()
    contrib = pd.DataFrame({"term": names[coo.col], "w": coo.data * clf.coef_[0][coo.col]})
    contrib = contrib.reindex(contrib["w"].abs().sort_values(ascending=False).index).head(10)
    # parole che il modello non conosce (altre lingue, errori di battitura); le stop word inglesi sono escluse apposta
    stop = vec.get_stop_words() or set()
    unknown = list(dict.fromkeys(w for w in cleaned.split() if w not in vec.vocabulary_ and w not in stop))
    return {"prob": prob, "terms": contrib.sort_values("w"), "model": True, "unknown": unknown}


def _load_example() -> None:
    choice = st.session_state.get("sent_example")
    if choice:
        st.session_state["review_text"] = SAMPLE_REVIEWS[choice]


with tab_nlp:
    # Alla prima apertura c'è già un esempio analizzato, così la card mostra subito come funziona il modello.
    if "review_text" not in st.session_state and "sent_result" not in st.session_state:
        st.session_state["sent_example"] = "Mista"
        st.session_state["review_text"] = SAMPLE_REVIEWS["Mista"]
        st.session_state["sent_result"] = analyze_sentiment(SAMPLE_REVIEWS["Mista"])

    with st.container(border=True, key="card-sent"):
        card_header("Prova il classificatore",
                    "Logistic Regression su TF-IDF (unigrammi e bigrammi). Scrivi una recensione in inglese.")
        c_in, c_out = st.columns([2, 3], gap="large")
        with c_in:
            st.pills("Esempi", list(SAMPLE_REVIEWS), key="sent_example", on_change=_load_example)
            with st.form("sentiment_form", border=False):
                text = st.text_area("Recensione", key="review_text", height=120,
                                    placeholder="es. Great pizza, friendly staff and fast service.")
                go_btn = st.form_submit_button("Analizza", type="primary", icon=":material/psychology:")
            if go_btn:
                if text.strip():
                    st.session_state["sent_result"] = analyze_sentiment(text)
                else:
                    st.session_state.pop("sent_result", None)
                    st.warning("Scrivi una recensione prima di avviare l'analisi.")
            res = st.session_state.get("sent_result")
            if res and not res["model"]:
                st.caption("Stima euristica: i modelli del Notebook 03 non sono stati trovati.")
            elif res:
                st.caption(
                    "La percentuale dice quanto il modello è sicuro che la recensione sia positiva, non quanto è "
                    "entusiasta. Parole forti come «delicious» o «love» la alzano molto; parole comuni come «like» "
                    "o «service» pesano poco o in negativo, perché compaiono spesso anche nelle recensioni "
                    "negative. Il modello conosce solo l'inglese."
                    + (f" Parole ignorate perché sconosciute al modello: {', '.join(res['unknown'][:8])}."
                       if res.get("unknown") else "")
                )
        with c_out:
            if not res:
                st.info("Scegli un esempio o scrivi una recensione, poi premi **Analizza**: qui compaiono la "
                        "probabilità che sia positiva e le parole che hanno pesato di più.",
                        icon=":material/psychology:")
            else:
                prob = res["prob"]
                # Il modello decide a 50%, ma vicino a quella soglia la scelta è quasi un testa o croce:
                # tra 40% e 60% la recensione è mostrata come incerta.
                uncertain = UNCERTAIN_LOW <= prob <= UNCERTAIN_HIGH
                lean = "positivo" if prob >= 0.5 else "negativo"
                with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
                    st.metric("Probabilità che sia positiva", fmt_pct(prob), width=250)
                    if uncertain:
                        st.badge(f"Incerto, di poco {lean}", icon=":material/balance:", color="orange")
                    elif prob >= 0.5:
                        st.badge("Sentiment positivo", icon=":material/thumb_up:", color="green")
                    else:
                        st.badge("Sentiment negativo", icon=":material/thumb_down:", color="red")
                if uncertain:
                    t = res["terms"]
                    pos_w = ", ".join(f"«{w}»" for w in t.loc[t["w"] > 0].sort_values("w", ascending=False)["term"].head(2))
                    neg_w = ", ".join(f"«{w}»" for w in t.loc[t["w"] < 0].sort_values("w")["term"].head(2))
                    why = (f" Qui le parole positive ({pos_w}) e quelle negative ({neg_w}) quasi si annullano."
                           if pos_w and neg_w else "")
                    st.caption(
                        f"Il modello etichetta «positiva» ogni recensione sopra il 50%, ma tra "
                        f"{fmt_pct(UNCERTAIN_LOW, 0)} e {fmt_pct(UNCERTAIN_HIGH, 0)} la differenza è minima: "
                        f"è come un testa o croce, tipico delle recensioni miste.{why}"
                    )
                terms = res["terms"]
                if not terms.empty:
                    st.markdown("**Termini che hanno pesato di più**")
                    fig_terms = go.Figure()
                    for name, mask, color in [("Verso positivo", terms["w"] > 0, POSITIVE),
                                              ("Verso negativo", terms["w"] <= 0, NEGATIVE)]:
                        fig_terms.add_bar(
                            x=terms.loc[mask, "w"], y=terms.loc[mask, "term"], orientation="h", name=name,
                            marker=dict(color=color, cornerradius=4),
                            hovertemplate="<b>%{y}</b><br>contributo %{x:+.3f}<extra>" + name + "</extra>",
                        )
                    style_fig(fig_terms, height=max(220, 26 * len(terms) + 90), horizontal=True)
                    fig_terms.update_layout(
                        showlegend=True, barmode="relative", bargap=0.35,
                        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=12)),
                        margin=dict(l=4, r=12, t=30, b=4),
                    )
                    fig_terms.update_yaxes(categoryorder="array", categoryarray=terms["term"].tolist())
                    fig_terms.update_xaxes(title_text="Contributo al logit (TF-IDF × coefficiente)",
                                           zeroline=True, zerolinecolor=AXIS, zerolinewidth=1)
                    show_fig(fig_terms, "fig-terms")

    # metriche e matrice di confusione affiancate, con le card alte uguali
    m_col, cm_col = st.columns(2, gap="medium")
    with m_col, st.container(border=True, key="card-sent-metrics", height="stretch"):
        card_header("Prestazioni sul test set",
                    f"{fmt_int(sent_m.get('test_samples', 9000))} recensioni di test. Positiva = 4-5 stelle, "
                    "negativa = 1-2 stelle; le recensioni da 3 stelle sono escluse.")
        m1, m2 = st.columns(2, gap="small")
        m1.metric("F1-score", fmt_dec(sent_m.get("f1_score", 0.9696), 3))
        m2.metric("ROC-AUC", fmt_dec(sent_m.get("roc_auc", 0.9862), 3))
        m3, m4 = st.columns(2, gap="small")
        m3.metric("Precision", fmt_dec(sent_m.get("precision", 0.9548), 3))
        m4.metric("Recall", fmt_dec(sent_m.get("recall", 0.9849), 3))
        st.caption(f"Addestramento in {fmt_dec(sent_m.get('train_time_s', 0.39), 2)} s · "
                   f"inferenza in {fmt_dec(sent_m.get('inference_time_s', 0.00303) * 1000, 1)} ms "
                   "sull'intero test set.")

    with cm_col, st.container(border=True, key="card-sent-cm", height="stretch"):
        card_header("Matrice di confusione",
                    "Le stesse recensioni di test, divise secondo il voto vero e la risposta del modello.")
        (tn, fp), (fn, tp) = sent_m.get("confusion_matrix") or CM_NOTEBOOK
        n_neg, n_pos = tn + fp, fn + tp

        def cm_cell(n: int, tot: int, cls: str, ok: bool) -> str:
            mark = "✓ giuste" if ok else "✗ sbagliate"
            return (f'<div class="cm-cell {"ok" if ok else "ko"}"><span class="cm-n">{fmt_int(n)}</span>'
                    f'<span class="cm-p">{mark}, {fmt_pct(n / tot)} delle {cls}</span></div>')

        st.markdown(
            '<div class="cm">'
            '<div></div>'
            '<div class="cm-head">Il modello dice<br><b>negativa</b></div>'
            '<div class="cm-head">Il modello dice<br><b>positiva</b></div>'
            '<div class="cm-side">Era<br><b>negativa</b></div>'
            + cm_cell(tn, n_neg, "negative", True) + cm_cell(fp, n_neg, "negative", False)
            + '<div class="cm-side">Era<br><b>positiva</b></div>'
            + cm_cell(fn, n_pos, "positive", False) + cm_cell(tp, n_pos, "positive", True)
            + "</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"Ogni riga è il voto vero, ogni colonna la risposta del modello: in verde le risposte giuste "
            f"({fmt_int(tn + tp)} su {fmt_int(n_neg + n_pos)}). L'errore più comune è in alto a destra: "
            f"{fmt_int(fp)} recensioni negative su {fmt_int(n_neg)} prese per positive, perché le positive "
            f"sono il {fmt_pct(n_pos / (n_neg + n_pos), 0)} del test e il modello tende a dire «positiva»."
        )

    with st.container(border=True, key="card-topics"):
        card_header(f"Topic delle recensioni (LDA, {sent_m.get('num_topics', 5)} topic)",
                    "Parole più probabili per ogni topic, dal Notebook 03. «ve» e «don» vengono da "
                    "contrazioni come I've e don't.")
        cards = "".join(
            f'<div class="topic"><div class="topic-id">Topic {i}</div>'
            f'<div class="topic-name">{esc(name)}</div>'
            + "".join(f'<span class="chip">{esc(w)}</span>' for w in words) + "</div>"
            for i, (name, words) in enumerate(LDA_TOPICS, start=1)
        )
        st.markdown(f'<div class="topic-grid">{cards}</div>', unsafe_allow_html=True)


# --- Tab: raccomandazioni -----------------------------------------------------
with tab_rec:
    if sel.empty:
        st.info(NO_RESULTS, icon=":material/search_off:")
    else:
        with st.container(border=True, key="card-rec-form"):
            card_header("Locale di riferimento",
                        f"Scegli uno dei {fmt_int(len(sel))} locali della selezione: "
                        "i più recensiti sono in cima.")
            with st.form("rec_form", border=False):
                options = sel.sort_values("review_count", ascending=False).index.tolist()
                f1, f2 = st.columns([3, 1], gap="small", vertical_alignment="bottom")
                ref = f1.selectbox(
                    "Locale", options,
                    format_func=lambda i: f"{df.at[i, 'name']} — {df.at[i, 'address'] or df.at[i, 'city']}",
                )
                top_k = f2.number_input("Quanti consigli", min_value=3, max_value=15, value=6, step=1)
                with st.expander("Opzioni avanzate", icon=":material/tune:"):
                    st.caption("Cambiano i consigli di KNN e SVD. Il modello Keras ha le sue opzioni nella sua scheda.")
                    skip_chain = st.checkbox(
                        "Un solo locale per nome (niente catene)", value=True,
                        help="Toglie dai consigli i locali con lo stesso nome di quello scelto e i doppioni tra "
                             "loro. Senza, partendo da uno Starbucks i consigli sarebbero soprattutto altri "
                             "Starbucks: simili per forza, ma inutili.",
                    )
                    if svd_live:
                        svd_city = st.checkbox(
                            "SVD: solo locali della stessa città", value=True,
                            help="L'SVD consiglia i locali recensiti dagli stessi utenti, che spesso viaggiano: "
                                 "senza questa opzione possono uscire locali di altre città, per esempio da "
                                 "Philadelphia a New Orleans. Il KNN invece cerca sempre in tutto il dataset.",
                        )
                    else:
                        svd_city = st.checkbox(
                            "SVD: mostra solo locali di altre città", value=True,
                            help="Senza il modello SVD del notebook i consigli vengono dallo spazio latente delle "
                                 "feature: con questa opzione si vedono solo locali di altre città.",
                        )
                st.form_submit_button("Trova locali simili", type="primary", icon=":material/search:")

        r = df.loc[ref]
        with st.container(border=True, key="card-ref"):
            price = f" · {'&#36;' * int(r['price'])}" if pd.notna(r["price"]) else ""
            ref_cats = [c.strip() for c in r["categories"].split(",") if c.strip()]
            chips = chips_html(ref_cats, 12)
            st.markdown(
                f'<div class="ref-name">{esc(r["name"])}</div>'
                f'<div class="ref-meta">{esc(r["address"])}, {esc(r["city"])} · '
                f'<span style="color:{YELP_RED};font-weight:600">★ {fmt_dec(r["stars"])}</span> · '
                f'{fmt_int(r["review_count"])} recensioni{price}</div>{chips}',
                unsafe_allow_html=True,
            )

        knn = models["knn"]
        features = getattr(knn, "_fit_X", None) if knn is not None else None
        has_knn = features is not None and features.shape[0] == len(df)

        def make_filter():
            """Esclude il locale scelto e, se richiesto, i doppioni con lo stesso nome (catene)."""
            seen = {r["name"]}

            def keep(i: int) -> bool:
                if i == ref:
                    return False
                if skip_chain:
                    name = df.at[i, "name"]
                    if name in seen:
                        return False
                    seen.add(name)
                return True
            return keep

        t_knn, t_svd, t_dl = st.tabs(["Content-based (KNN)", "Fattori latenti (SVD)", "Neural CF (Keras)"])

        with t_knn, st.container(border=True, key="card-knn"):
            if has_knn:
                card_header("Locali con attributi più simili",
                            f"NearestNeighbors con distanza coseno su {features.shape[1]} feature "
                            "(categorie, ambiente, pasti, parcheggio, prezzo...). Modello content_knn_model.joblib.")
                dists, idx = knn.kneighbors(features[ref:ref + 1], n_neighbors=min(int(top_k) * 5 + 1, len(df)))
                keep = make_filter()
                picked = [(int(i), 1.0 - float(d)) for d, i in zip(dists[0], idx[0]) if keep(int(i))][: int(top_k)]
            else:
                card_header("Locali con categorie più simili",
                            "Modello KNN non disponibile: similarità coseno tra gli insiemi di categorie.")
                ref_cats = {c.strip() for c in r["categories"].split(",") if c.strip()} - GENERIC_CATS
                pool = df[df["city"] == r["city"]]
                scores = pool["categories"].map(
                    lambda c: len(ref_cats & ({x.strip() for x in c.split(",")} - GENERIC_CATS))
                    / max(np.sqrt(len(ref_cats) * max(len(c.split(",")), 1)), 1e-9))
                keep = make_filter()
                picked = [(int(i), float(s)) for i, s in scores.sort_values(ascending=False).items()
                          if keep(int(i))][: int(top_k)]
            if picked:
                results_table(to_result_rows([i for i, _ in picked], [s for _, s in picked], "Similarità"),
                              "Similarità", "1 − distanza coseno tra i vettori di feature.")
            else:
                st.info("Nessun locale simile trovato con queste opzioni.")

        with t_svd, st.container(border=True, key="card-svd"):
            if svd_live:
                s = cf_core["svd"]
                card_header(
                    "Locali apprezzati dagli stessi utenti",
                    f"TruncatedSVD del Notebook 04 (svd_model.joblib, {s['k']} componenti) sulla matrice "
                    f"{fmt_int(len(s['rows']))} locali × {fmt_int(s['n_users'])} utenti. Il punteggio è la "
                    "correlazione tra i vettori latenti dei due locali, come in recommend_svd. "
                    "Non dipende da chi lo chiede: per lo stesso locale la lista è uguale per tutti; "
                    "i consigli su misura per un utente sono in Neural CF (Keras).",
                )
                pos = np.flatnonzero(s["rows"] == ref)
                if pos.size == 0:
                    covered = sel[sel.index.isin(s["rows"])].nlargest(4, "review_count")
                    msg = ("Il modello collaborativo copre solo i 2.500 locali più recensiti del dataset e "
                           "questo non è tra quelli.")
                    if not covered.empty:
                        msg += " Nella selezione ci sono, per esempio: " + ", ".join(covered["name"]) + "."
                    st.info(msg, icon=":material/info:")
                else:
                    corr = s["z"] @ s["z"][pos[0]]
                    keep = make_filter()
                    picked = []
                    for j in np.argsort(-corr):
                        i = int(s["rows"][j])
                        if i < 0 or (svd_city and df.at[i, "city"] != r["city"]) or not keep(i):
                            continue
                        picked.append((i, float(corr[j])))
                        if len(picked) >= int(top_k):
                            break
                    if picked:
                        results_table(to_result_rows([i for i, _ in picked], [c for _, c in picked], "Correlazione"),
                                      "Correlazione",
                                      "Correlazione tra i vettori latenti: vicino a 1 se i due locali piacciono "
                                      "agli stessi utenti.")
                    else:
                        st.info("Nessun locale trovato: togli «SVD: solo locali della stessa città» nelle opzioni avanzate.")
                st.caption(
                    f"Matrice ricostruita da {cf.RATINGS_FILE}: la varianza spiegata ricalcolata "
                    f"({fmt_pct(s['var'], 2)}) è quella del notebook, quindi utenti e locali sono gli stessi."
                )
            elif has_knn:
                z, var = latent_space(features)
                card_header(
                    "Locali vicini nello spazio latente",
                    f"TruncatedSVD a 16 componenti sulle feature dei locali (varianza spiegata "
                    f"{fmt_pct(var)}), poi similarità coseno tra i vettori latenti.",
                )
                sims = z @ z[ref]
                order = np.argsort(-sims)
                mask_city = (df["city"] != r["city"]).to_numpy() if svd_city else np.ones(len(df), bool)
                keep = make_filter()
                picked = []
                for i in order:
                    if mask_city[i] and keep(int(i)):
                        picked.append((int(i), float(sims[i])))
                        if len(picked) >= int(top_k):
                            break
                results_table(to_result_rows([i for i, _ in picked], [s for _, s in picked], "Affinità"),
                              "Affinità", "Similarità coseno nello spazio a 16 componenti SVD.")
                st.caption(
                    "Nel Notebook 04 la TruncatedSVD è applicata alla matrice utenti × locali "
                    f"(182.276 valutazioni, {fmt_int(svd_m.get('components', 30))} componenti, varianza spiegata "
                    f"{fmt_pct(svd_m.get('explained_variance', 0.2248))}). Per usarla qui serve "
                    f"{cf.RATINGS_FILE} (vedi la scheda Neural CF), quindi lo spazio latente è costruito sugli "
                    "attributi dei locali."
                )
            else:
                card_header("Fattori latenti (SVD)")
                st.info("Servono le feature del modello content_knn_model.joblib, che non è disponibile.")

        with t_dl, st.container(border=True, key="card-dl"):
            card_header("Neural Collaborative Filtering (Keras)",
                        "Stima il voto che un utente darebbe a un locale, imparando embedding di utenti e locali.")
            metrics_row = st.container()
            if keras_live:
                k = cf_core["keras"]
                users = cf_core["users"]
                user_ids = cf_core["user_ids"]
                item_rows = cf_core["item_rows"]
                has_prof = "fans" in users.columns

                def user_name(u: int) -> str:
                    name = users.at[u, "name"] if has_prof else None
                    return str(name) if isinstance(name, str) and name.strip() else f"Utente {user_ids[u][:8]}…"

                # tre modi di dire "utente importante": quanto scrive, quanti lo seguono, quanti amici ha
                if has_prof:
                    sort_by = st.segmented_control(
                        "Ordina gli utenti", ["Più recensioni", "Più fan", "Più amici"],
                        default="Più recensioni", key="dl_sort",
                        help="**Più recensioni**: chi ha dato più voti ai locali del modello, cioè quanto scrive. "
                             "**Più fan**: chi ha più fan su Yelp, persone che seguono le sue recensioni senza "
                             "essere ricambiate (come i follower). **Più amici**: chi ha più amici su Yelp, "
                             "un'amicizia reciproca; in cima c'è anche il primo influencer della rete del Notebook 02.",
                    ) or "Più recensioni"
                else:
                    sort_by = "Più recensioni"
                sort_cols = {"Più recensioni": ["n", "mean"], "Più fan": ["fans", "n"], "Più amici": ["n_friends", "n"]}
                order_u = (users.index.tolist() if sort_by == "Più recensioni"
                           else users.sort_values(sort_cols[sort_by], ascending=False).index.tolist())

                def user_label(u: int) -> str:
                    parts = [user_name(u), f"{fmt_int(users.at[u, 'n'])} valutazioni", str(users.at[u, "city"])]
                    if has_prof and pd.notna(users.at[u, "fans"]):
                        parts.append(f"{fmt_int(users.at[u, 'fans'])} fan")
                    if users.at[u, "sna"]:
                        parts.append("influencer")
                    return " · ".join(parts)

                with st.form("keras_form", border=False):
                    u1, u2 = st.columns([3, 1], gap="small", vertical_alignment="bottom")
                    u_sel = u1.selectbox(
                        "Utente", order_u, format_func=user_label,
                        help=f"I {fmt_int(len(users))} utenti del modello. La città è quella in cui hanno "
                             "recensito di più." + (" Yelp mostra solo il nome di battesimo." if has_prof else
                                                    " Senza yelp_cf_users.parquet gli utenti hanno solo un codice "
                                                    "anonimo (vedi scripts/build_cf_users.py)."),
                    )
                    k_dl = u2.number_input("Quanti consigli", min_value=3, max_value=15, value=6, step=1, key="k_dl")
                    dl_city = st.checkbox("Solo locali della città principale dell'utente", value=True)
                    st.form_submit_button("Consiglia", type="primary", icon=":material/recommend:")

                t0 = time.perf_counter()
                pred = cf.keras_predict(k["w"], np.full(cf_core["n_b"], u_sel), np.arange(cf_core["n_b"]))
                latency_ms = (time.perf_counter() - t0) * 1000
                uh = cf_core["hist"][cf_core["hist"]["u"] == u_sel]
                rated = set(uh["b"].tolist())
                home = users.at[u_sel, "city"]
                seen_names: set[str] = set()
                picked = []
                for j in np.argsort(-pred):
                    i = int(item_rows[j])
                    if i < 0 or int(j) in rated or (dl_city and df.at[i, "city"] != home):
                        continue
                    if df.at[i, "name"] in seen_names:
                        continue
                    seen_names.add(df.at[i, "name"])
                    picked.append((i, float(pred[j])))
                    if len(picked) >= int(k_dl):
                        break

                with metrics_row:
                    d1, d2, d3, d4 = st.columns(4, gap="small")
                    test_help = (f"Ricalcolato ora sulle {fmt_int(k['n_test'])} valutazioni di test "
                                 "(split 80/20 del notebook).")
                    d1.metric("RMSE", fmt_dec(k["rmse"], 3), help=test_help, border=True)
                    d2.metric("MAE", fmt_dec(k["mae"], 3), help=test_help, border=True)
                    d3.metric("Addestramento", f"{fmt_dec(dl_m.get('train_time_s', 10.09), 1)} s",
                              help="Tempo misurato nel Notebook 04.", border=True)
                    d4.metric("Latenza", f"{fmt_dec(latency_ms, 1)} ms", border=True,
                              help=f"Tempo per stimare il voto dell'utente su tutti i {fmt_int(cf_core['n_b'])} "
                                   "locali, calcolato ora con i pesi del modello. Nel notebook, con "
                                   f"model.predict, servivano {fmt_dec(dl_m.get('infer_time_ms', 396.07), 0)} ms.")

                col_h, col_r = st.columns([2, 3], gap="medium")
                with col_h, st.container(border=True, key="card-dl-user"):
                    urow = users.loc[u_sel]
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
                    stats = []
                    if has_prof and pd.notna(urow.get("fans")):
                        if pd.notna(urow.get("since_year")):
                            stats.append(f"su Yelp dal {int(urow['since_year'])}")
                        stats += [plural(urow["review_count"], "recensione", "recensioni") + " in tutto",
                                  f"{fmt_int(urow['fans'])} fan", plural(urow["n_friends"], "amico", "amici"),
                                  plural(urow["useful"], "voto «utile»", "voti «utile»")]
                    niche = urow["niche"]
                    niche_html = ("".join(f'<span class="chip">{esc(c)}</span>' for c in niche) if niche
                                  else '<span class="profile-stats">gusti vari, nessuna categoria prevalente</span>')
                    st.markdown(
                        f'<div class="profile-name">{esc(user_name(u_sel))}'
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
                    # un utente può aver recensito lo stesso locale più volte: si tiene la media dei suoi voti
                    fav = (uh[uh["row"] >= 0].groupby("row", as_index=False)["stars"].mean()
                           .assign(rc=lambda t: df["review_count"].to_numpy()[t["row"]]))
                    fav = fav.sort_values(["stars", "rc"], ascending=False).head(5)
                    items_html = []
                    for rank, (_, h) in enumerate(fav.iterrows(), start=1):
                        b_row = df.loc[int(h["row"])]
                        items_html.append(
                            f'<li class="rank-item"><span class="rank-n">{rank}</span><div class="rank-body">'
                            f'<div class="rank-name">{esc(b_row["name"])}</div>'
                            f'<div class="rank-meta">voto dell\'utente <span class="star">★ {fmt_dec(h["stars"], 0 if h["stars"] % 1 == 0 else 1)}</span>'
                            f' · {esc(b_row["city"])}</div>'
                            f'<div class="rank-cats">{cats_html(b_row["categories"])}</div></div></li>'
                        )
                    st.markdown(f'<ol class="rank-list">{"".join(items_html)}</ol>', unsafe_allow_html=True)
                with col_r, st.container(border=True, key="card-dl-recs"):
                    card_header("Consigli per questo utente",
                                "Locali non ancora valutati con il voto previsto più alto.")
                    if picked:
                        rows_dl = to_result_rows([i for i, _ in picked], [p for _, p in picked], "Previsto",
                                                 bounds=(1.0, 5.0)).drop(columns=["Recensioni"])
                        if dl_city:
                            rows_dl = rows_dl.drop(columns=["Città"])
                        results_table(
                            rows_dl,
                            "Previsto",
                            "Voto stimato dal modello per questo utente (limitato alla scala 1-5).", stars=True,
                        )
                    else:
                        st.info("Nessun locale da consigliare: togli il filtro sulla città.")

                ref_pos = np.flatnonzero(item_rows == ref)
                if ref_pos.size:
                    j = int(ref_pos[0])
                    real = uh.loc[uh["b"] == j, "stars"]
                    real_txt = (f"l'utente gli ha dato {fmt_dec(real.mean(), 0)} ★" if len(real)
                                else "l'utente non l'ha valutato")
                    st.markdown(
                        f"Voto previsto per il locale di riferimento, **{esc(r['name'])}**: "
                        f"**{fmt_dec(float(np.clip(pred[j], 1, 5)), 2)} ★** ({real_txt})."
                    )
                else:
                    st.caption("Il locale di riferimento non è tra i 2.500 coperti dal modello, quindi non c'è "
                               "una previsione per lui.")
            else:
                with metrics_row:
                    d1, d2, d3, d4 = st.columns(4, gap="small")
                    d1.metric("RMSE", fmt_dec(dl_m.get("rmse", 0.9177), 3), border=True)
                    d2.metric("MAE", fmt_dec(dl_m.get("mae", 0.7336), 3), border=True)
                    d3.metric("Addestramento", f"{fmt_dec(dl_m.get('train_time_s', 10.09), 1)} s", border=True)
                    d4.metric("Latenza", f"{fmt_dec(dl_m.get('infer_time_ms', 396.07), 0)} ms", border=True)
                if cf_core["error"] or (cf_core["keras"] is not None and not keras_live):
                    detail = (f"RMSE ricalcolato {fmt_dec(cf_core['keras']['rmse'], 3)} invece di "
                              f"{fmt_dec(dl_m.get('rmse', 0), 3)}" if cf_core["keras"] else cf_core["error"])
                    st.warning(f"{cf.RATINGS_FILE} non corrisponde al modello salvato ({detail}). "
                               "Rigeneralo con lo script indicato sotto.", icon=":material/warning:")
                elif not cf_core["has_keras"]:
                    st.info("Manca keras_recommender.keras, salvato dal Notebook 04: qui ci sono solo le metriche.",
                            icon=":material/info:")
                else:
                    st.info(
                        "Il modello keras_recommender.keras c'è, ma per usarlo servono gli indici di utenti e locali, "
                        "che il Notebook 04 non salva. Si ricostruiscono dalle recensioni con:",
                        icon=":material/info:",
                    )
                if cf_core["has_keras"]:
                    st.code("uv run python scripts/build_cf_ratings.py /percorso/yelp_reviews.parquet",
                            language="bash")

            with st.expander("Come funziona il modello", icon=":material/schema:"):
                st.markdown(
                    "- **Dati:** 182.276 valutazioni dei 5.000 utenti più attivi sui 2.500 locali più recensiti, "
                    "divise 80/20 tra training e test.\n"
                    f"- **Architettura:** embedding di utente e locale a {dl_m.get('embedding_dim', 32)} dimensioni "
                    "con bias, prodotto scalare più un ramo denso (Dense 32 ReLU, Dropout 0,2); Adam con "
                    "learning rate 0,005 ed early stopping sulla validation loss.\n"
                    f"- **Come leggere il MAE:** in media la previsione si discosta di "
                    f"{fmt_dec(dl_m.get('mae', 0.7336), 2)} stelle dal voto reale.\n"
                    "- **In questa dashboard:** i pesi vengono letti da keras_recommender.keras e il calcolo è "
                    "fatto in NumPy, con lo stesso risultato di model.predict ma senza caricare TensorFlow."
                )


# --- Tab: benchmark ---------------------------------------------------------------
with tab_bench:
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
    # Il Notebook 02 non misura i tempi: scripts/time_network.py li rimisura in locale con lo stesso codice
    net_t = net_m.get("timing", {})
    net_local = pd.notna(bench.at[0, "Training (s)"])
    bench["Fonte tempi"] = ["Riesecuzione locale del Notebook 02" if net_local else "Non misurati"] + \
        ["Notebook (Colab)"] * (len(bench) - 1)
    bench["Etichetta"] = bench["Modello"]
    if net_local:
        bench.at[0, "Etichetta"] = "NetworkX + Louvain (locale)"
    if net_local:
        runs = net_m.get("train_runs_s", [])
        net_note = (f"I tempi della rete non sono nel Notebook 02: scripts/time_network.py li misura rieseguendo "
                    f"il suo codice sugli stessi dati ({fmt_int(net_m.get('num_nodes', 1000))} nodi, "
                    f"{fmt_int(net_m.get('num_edges', 27988))} archi, stessi influencer) su "
                    f"{net_t.get('cpu', 'un PC locale')}, non su Colab: mediana di {len(runs) or 5} esecuzioni. "
                    "Training = grafo + centralità + Louvain; latenza = un suggerimento di amicizia.")
    else:
        net_note = "Il Notebook 02 non misura i tempi dell'analisi di rete (scripts/time_network.py li ricava)."

    with st.container(border=True, key="card-bench-table"):
        card_header("Modelli della pipeline",
                    "Tempi misurati nei notebook su Colab" + (", tranne la rete (vedi sotto)." if net_local else "."))
        shown = bench.drop(columns=["Fonte tempi", "Etichetta"])
        shown["Training (s)"] = bench["Training (s)"].map(lambda v: "—" if pd.isna(v) else fmt_dec(v, 2))
        shown["Latenza (ms)"] = bench["Latenza (ms)"].map(lambda v: "—" if pd.isna(v) else fmt_dec(v, 1))
        st.dataframe(shown, hide_index=True, width="stretch")
        st.caption(net_note)
        download_csv(bench.drop(columns=["Etichetta"]), "yelp_benchmark_modelli.csv", key="csv-bench")

    timed = bench.dropna(subset=["Training (s)"])

    def bench_bar(values: pd.Series, unit: str, digits: int) -> go.Figure:
        order = values.sort_values().index
        fig = go.Figure(go.Bar(
            x=values[order], y=timed.loc[order, "Etichetta"], orientation="h",
            marker=dict(color=YELP_RED, cornerradius=4),
            text=[f"{fmt_dec(v, digits)} {unit}" for v in values[order]], textposition="outside",
            cliponaxis=False, textfont=dict(color=INK, size=12),
            hovertemplate="<b>%{y}</b><br>%{x:,.2f} " + unit + "<extra></extra>",
        ))
        style_fig(fig, height=60 + 45 * len(values), horizontal=True).update_layout(
            margin=dict(l=4, r=70, t=10, b=4), bargap=0.5)
        fig.update_xaxes(range=[0, values.max() * 1.2])
        return fig

    b1, b2 = st.columns(2, gap="medium")
    with b1, st.container(border=True, key="card-train"):
        card_header("Tempo di addestramento",
                    "Secondi: una esecuzione nel notebook" + (", la rete in locale (mediana)." if net_local else "."))
        show_fig(bench_bar(timed["Training (s)"], "s", 2), "fig-train")
    with b2, st.container(border=True, key="card-latency"):
        card_header("Latenza di inferenza",
                    "Millisecondi per una richiesta (sentiment: intero test set"
                    + ("; rete: un suggerimento di amicizia)." if net_local else ")."))
        show_fig(bench_bar(timed["Latenza (ms)"], "ms", 1), "fig-latency")

    n1, n2 = st.columns([2, 3], gap="medium")
    with n1, st.container(border=True, key="card-net"):
        card_header("Rete sociale degli utenti (Notebook 02)",
                    "Grafo di amicizie tra gli utenti più attivi, comunità trovate con Louvain.")
        a, b = st.columns(2, gap="small")
        a.metric("Nodi", fmt_int(net_m.get("num_nodes", 1000)))
        b.metric("Archi", fmt_int(net_m.get("num_edges", 27988)))
        c, d = st.columns(2, gap="small")
        c.metric("Densità", fmt_dec(net_m.get("density", 0.0560), 4))
        d.metric("Comunità", fmt_int(net_m.get("num_communities", 3)))
    with n2, st.container(border=True, key="card-influencers"):
        card_header("Utenti più connessi", "Degree centrality: quota degli altri utenti del grafo con cui sono amici.")
        infl = pd.DataFrame(net_m.get("top_influencers", []))
        if infl.empty:
            st.info("network_metrics.json non disponibile.")
        else:
            infl = infl.sort_values("degree_centrality")
            prof_all = cf_core.get("profiles")
            names = (prof_all["name"].reindex(infl["user_id"]).to_numpy() if prof_all is not None
                     else [None] * len(infl))
            infl["label"] = [f"{n} ({u[:4]}…)" if isinstance(n, str) else u[:8] + "…"
                             for n, u in zip(names, infl["user_id"])]
            fig_infl = go.Figure(go.Bar(
                x=infl["degree_centrality"], y=infl["label"], orientation="h",
                customdata=infl["user_id"], marker=dict(color=YELP_RED, cornerradius=4),
                text=[fmt_pct(v, 0) for v in infl["degree_centrality"]], textposition="outside",
                cliponaxis=False, textfont=dict(color=INK, size=12),
                hovertemplate="<b>%{customdata}</b><br>degree centrality %{x:.3f}<extra></extra>",
            ))
            style_fig(fig_infl, height=330, horizontal=True).update_layout(margin=dict(l=4, r=48, t=10, b=4),
                                                                          bargap=0.35)
            fig_infl.update_xaxes(range=[0, infl["degree_centrality"].max() * 1.18], tickformat=".0%")
            show_fig(fig_infl, "fig-infl")

    with st.container(border=True, key="card-summary"):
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
