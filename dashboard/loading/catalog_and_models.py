from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.loading.file_paths import find

KEEP_COLS = ["business_id", "name", "address", "city", "state", "postal_code",
             "latitude", "longitude", "stars", "review_count", "categories"]
MODEL_FILES = {"sentiment": "sentiment_model.joblib", "tfidf": "tfidf_vectorizer.joblib",
               "knn": "content_knn_model.joblib"}
METRIC_FILES = ["sentiment_metrics", "recommender_metrics", "network_metrics"]


def _price_level(attrs) -> int | None:
    """fascia di prezzo da 1 a 4 (attributo RestaurantsPriceRange2), none se manca."""
    if isinstance(attrs, dict):
        v = str(attrs.get("RestaurantsPriceRange2", "")).strip()
        if v in {"1", "2", "3", "4"}:
            return int(v)
    return None


def _demo_catalog() -> pd.DataFrame:
    """dati sintetici, usati solo se yelp_businesses.parquet non c'è."""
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
def load_catalog(path: str | None) -> pd.DataFrame:
    """catalogo dei locali pulito per la dashboard.

    l'ordine delle righe resta quello del parquet, perché il knn del notebook 04 indicizza i locali
    per posizione. la stessa città scritta in modi diversi ("tampa", "TAMPA", "indianapolis ")
    prende la grafia più frequente.
    """
    raw = pd.read_parquet(path) if path else _demo_catalog()
    raw = raw.reset_index(drop=True)
    df = raw[KEEP_COLS].copy()
    df["price"] = pd.array(
        raw["attributes"].map(_price_level) if "attributes" in raw else [None] * len(raw), dtype="Int64"
    )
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
    return df


@st.cache_resource(show_spinner="Caricamento dei modelli...")
def load_models() -> dict:
    """modelli del notebook 03 e 04 (sentiment, tf-idf, knn) e metriche json dei notebook."""
    import joblib

    out: dict = {"sentiment": None, "tfidf": None, "knn": None, "metrics": {}}
    for key, fname in MODEL_FILES.items():
        path = find(fname)
        if path:
            try:
                out[key] = joblib.load(path)
            except Exception:
                out[key] = None
    for name in METRIC_FILES:
        path = find(f"{name}.json")
        if path:
            try:
                out["metrics"][name] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                pass
    return out


@st.cache_resource(show_spinner="Calcolo dello spazio latente SVD...")
def latent_space(_features: np.ndarray, n_components: int = 16) -> tuple[np.ndarray, float]:
    """truncatedsvd sulle feature del modello content-based, con vettori normalizzati l2."""
    from sklearn.decomposition import TruncatedSVD

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    z = svd.fit_transform(np.asarray(_features, dtype=float))
    z /= np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-9, None)
    return z, float(svd.explained_variance_ratio_.sum())
