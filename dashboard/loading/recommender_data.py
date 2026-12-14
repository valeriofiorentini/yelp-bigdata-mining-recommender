import json

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.loading.file_paths import find
from dashboard.ml import collaborative_filtering as cf
from dashboard.ui.italian_format import cat_list


def _history(idx: dict, catalog: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """valutazioni del modello con la riga del catalogo e la città di ogni locale."""
    item_rows = pd.Index(catalog["business_id"]).get_indexer(idx["items"])
    hist = pd.DataFrame({"u": idx["u"], "b": idx["b"], "stars": idx["stars"]})
    rows = item_rows[hist["b"].to_numpy()]
    hist["row"] = rows
    hist["city"] = np.where(rows >= 0, catalog["city"].to_numpy()[np.clip(rows, 0, None)], "")
    return hist, item_rows


def _niche(hist: pd.DataFrame, catalog: pd.DataFrame) -> pd.Series:
    """per ogni utente fino a 3 categorie che recensisce molto più degli altri.

    servono almeno 3 locali della categoria e una frequenza almeno 1,5 volte quella media.
    """
    pairs = hist.loc[hist["row"] >= 0, ["u", "row"]].drop_duplicates()
    item_cats = pd.DataFrame(
        [(r, c) for r in pairs["row"].unique() for c in cat_list(catalog["categories"].iat[r])],
        columns=["row", "cat"],
    )
    uc = pairs.merge(item_cats, on="row")
    cnt = uc.groupby(["u", "cat"]).size().rename("k").reset_index()
    share_all = uc.groupby("cat").size() / len(pairs)
    cnt["lift"] = cnt["k"] / cnt["u"].map(pairs.groupby("u").size()) / cnt["cat"].map(share_all)
    cnt = cnt[(cnt["k"] >= 3) & (cnt["lift"] >= 1.5)].assign(score=lambda t: t["k"] * np.log(t["lift"]))
    return (cnt.sort_values(["u", "score"], ascending=[True, False]).groupby("u").head(3)
            .groupby("u")["cat"].agg(list))


def _users(hist: pd.DataFrame, idx: dict, catalog: pd.DataFrame) -> pd.DataFrame:
    """utenti del modello: valutazioni, voto medio, città principale, nicchia e influencer della rete."""
    home = (hist.groupby(["u", "city"]).size().rename("k").reset_index()
            .sort_values(["u", "k"], ascending=[True, False]).drop_duplicates("u").set_index("u")["city"])
    g = hist.groupby("u")
    users = pd.DataFrame({"n": g.size(), "mean": g["stars"].mean(), "city": home})
    niche = _niche(hist, catalog)
    users["niche"] = [niche.get(u, []) for u in users.index]
    net_file = find("network_metrics.json")
    net_ids = ({x["user_id"] for x in json.loads(net_file.read_text()).get("top_influencers", [])}
               if net_file else set())
    users["sna"] = [idx["users"][u] in net_ids for u in users.index]
    return users


def _with_profiles(users: pd.DataFrame, idx: dict) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """aggiunge nome, fan, amici e anzianità da yelp_cf_users.parquet, se c'è."""
    prof_file = find("yelp_cf_users.parquet")
    if not prof_file:
        return users, None
    prof = pd.read_parquet(prof_file).drop_duplicates("user_id").set_index("user_id")
    p = prof.reindex(idx["users"][users.index])
    p.index = users.index
    users = users.join(p)
    users["fans_pct"] = users["fans"].rank(pct=True)
    return users, prof


def _keras(idx: dict, n_ratings: int, n_u: int, n_b: int) -> dict:
    """pesi del modello keras e rmse/mae ricalcolati sullo stesso test set del notebook."""
    w = cf.load_keras_weights(find(cf.KERAS_FILE), n_u, n_b)
    test = cf.test_split(n_ratings)
    rmse, mae = cf.rmse_mae(idx["stars"][test], cf.keras_predict(w, idx["u"][test], idx["b"][test]))
    return {"w": w, "rmse": rmse, "mae": mae, "n_test": len(test)}


def _svd(ratings: pd.DataFrame, catalog: pd.DataFrame) -> dict | None:
    """spazio latente dei locali con il modello svd del notebook 04, none se le colonne non tornano."""
    import joblib

    svd = joblib.load(find(cf.SVD_FILE))
    x, svd_rows, svd_cols = cf.utility_matrix(ratings, getattr(svd, "feature_names_in_", None))
    if svd.components_.shape[1] != len(svd_cols):
        return None
    return {
        "z": cf.correlation_space(cf.svd_transform(svd, x)),
        "rows": pd.Index(catalog["business_id"]).get_indexer(svd_rows),
        "var": cf.explained_variance_ratio(svd, x), "k": svd.components_.shape[0],
        "n_users": len(svd_cols),
    }


@st.cache_resource(show_spinner="Caricamento dei modelli collaborativi...")
def load_cf(_catalog: pd.DataFrame) -> dict:
    """svd e neural cf del notebook 04, con gli indici ricostruiti da yelp_cf_ratings.parquet.

    se i file non sono coerenti con i modelli, keras e svd restano none e la dashboard mostra le metriche.
    """
    ratings_file = find(cf.RATINGS_FILE)
    out: dict = {
        "has_ratings": ratings_file is not None,
        "has_keras": find(cf.KERAS_FILE) is not None,
        "has_svd": find(cf.SVD_FILE) is not None,
        "keras": None, "svd": None, "error": None,
    }
    if not out["has_ratings"]:
        return out
    try:
        ratings = pd.read_parquet(ratings_file)
        idx = cf.index_ratings(ratings)
        hist, item_rows = _history(idx, _catalog)
        users, profiles = _with_profiles(_users(hist, idx, _catalog), idx)
        if profiles is not None:
            out["profiles"] = profiles
        out.update(
            user_ids=idx["users"], item_rows=item_rows, hist=hist, n_ratings=len(ratings),
            users=users.sort_values(["n", "mean"], ascending=False),
            n_u=len(idx["users"]), n_b=len(idx["items"]),
        )
        if out["has_keras"]:
            out["keras"] = _keras(idx, len(ratings), out["n_u"], out["n_b"])
        if out["has_svd"]:
            out["svd"] = _svd(ratings, _catalog)
    except Exception as e:
        out["error"] = str(e)
        out["keras"] = out["svd"] = None
    return out
