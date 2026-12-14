from __future__ import annotations

import io
import warnings
import zipfile
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

RATINGS_FILE = "yelp_cf_ratings.parquet"
KERAS_FILE = "keras_recommender.keras"
SVD_FILE = "svd_model.joblib"

TOP_USERS = 5000
TOP_BUSINESSES = 2500
TEST_SIZE = 0.20
RANDOM_SEED = 42
DENSE_ROWS = 182_276


def dense_ratings(
    reviews_path: str | Path,
    users: list[str] | None = None,
    expected_rows: int | None = None,
    score: Callable[[pd.DataFrame], float] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """valutazioni dei 5.000 utenti più attivi sui 2.500 locali più recensiti (cella 12 del notebook 04).

    al confine della selezione ci sono utenti e locali a pari merito, che il notebook ha preso in un
    ordine non riproducibile (sort di polars non stabile). gli utenti sono quelli di `users`
    (svd_model.feature_names_in_, gli stessi della matrice del notebook). per i locali si provano le
    combinazioni dei pari merito che danno `expected_rows` valutazioni (182.276 nel log del notebook)
    e si tiene quella con `score` più basso, cioè lo scarto minimo dalle metriche keras del notebook.
    """

    rev = pl.read_parquet(reviews_path, columns=["user_id", "business_id", "stars"])
    info: dict = {"reviews": rev.height}
    top: dict[str, list] = {}
    sure: dict[str, list] = {}
    tied: dict[str, list] = {}
    for col, k in (("user_id", TOP_USERS), ("business_id", TOP_BUSINESSES)):
        counts = rev.group_by(col).len().sort("len", descending=True)
        top[col] = counts.head(k)[col].to_list()
        cut = int(counts["len"][k - 1])
        sure[col] = counts.filter(pl.col("len") > cut)[col].to_list()
        tied[col] = sorted(counts.filter(pl.col("len") == cut)[col].to_list())
        info[col] = {"boundary_count": cut, "tied_total": len(tied[col]), "tied_selected": k - len(sure[col])}

    keep_users = list(users) if users is not None else top["user_id"]
    rev_u = rev.filter(pl.col("user_id").is_in(keep_users))

    def build(businesses: list[str]) -> pd.DataFrame:
        return rev_u.filter(pl.col("business_id").is_in(businesses)).to_pandas()

    need = info["business_id"]["tied_selected"]
    if expected_rows is None or need == len(tied["business_id"]):
        return build(top["business_id"]), info

    per_b = dict(rev_u.filter(pl.col("business_id").is_in(tied["business_id"]))
                 .group_by("business_id").len().iter_rows())
    k_tied = [per_b.get(b, 0) for b in tied["business_id"]]
    base = rev_u.filter(pl.col("business_id").is_in(sure["business_id"])).height
    target = expected_rows - base
    candidates = [c for c in combinations(range(len(k_tied)), need)
                  if sum(k_tied[i] for i in c) == target and all(k_tied[i] > 0 for i in c)]
    info["tie_candidates"] = len(candidates)
    if not candidates:
        return build(top["business_id"]), info
    best = None
    for c in candidates:
        chosen = sure["business_id"] + [tied["business_id"][i] for i in c]
        dense = build(chosen)
        err = score(dense) if score is not None else 0.0
        if best is None or err < best[0]:
            best = (err, dense)
        if score is None:
            break
    info["tie_score"] = best[0]
    return best[1], info


def index_ratings(ratings: pd.DataFrame) -> dict:
    """indici di utenti e locali nell'ordine di prima comparsa, come user_list e business_list nel notebook."""
    users = ratings["user_id"].unique()
    items = ratings["business_id"].unique()
    u = pd.Index(users).get_indexer(ratings["user_id"])
    b = pd.Index(items).get_indexer(ratings["business_id"])
    return {"users": users, "items": items, "u": u.astype(np.int64), "b": b.astype(np.int64),
            "stars": ratings["stars"].to_numpy(dtype=np.float32)}


def test_split(n: int) -> np.ndarray:
    """righe di test, identiche a train_test_split(df_dense, test_size=0.20, random_state=42)."""
    from sklearn.model_selection import train_test_split

    _, test_idx = train_test_split(np.arange(n), test_size=TEST_SIZE, random_state=RANDOM_SEED)
    return test_idx


def utility_matrix(ratings: pd.DataFrame, cols: np.ndarray | None = None):
    """pivot sparso locali × utenti come pandas.pivot_table (media dei voti, 0 se assente).

    `cols` fissa l'ordine delle colonne (svd_model.feature_names_in_), altrimenti è alfabetico.
    """
    from scipy import sparse

    g = ratings.groupby(["business_id", "user_id"], sort=False)["stars"].mean().reset_index()
    rows = np.sort(g["business_id"].unique())
    cols = np.sort(g["user_id"].unique()) if cols is None else np.asarray(cols)
    r = np.searchsorted(rows, g["business_id"].to_numpy())
    c = pd.Index(cols).get_indexer(g["user_id"])
    if (c < 0).any():
        raise ValueError("Nelle valutazioni ci sono utenti che il modello SVD non conosce.")
    x = sparse.csr_matrix((g["stars"].to_numpy(dtype=np.float64), (r, c)), shape=(len(rows), len(cols)))
    return x, rows, cols


def svd_transform(svd, x) -> np.ndarray:
    """proiezione nello spazio latente; l'avviso di sklearn sui nomi delle colonne è superfluo."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return svd.transform(x)


def explained_variance_ratio(svd, x) -> float:
    """varianza spiegata calcolata come in TruncatedSVD, sulla matrice x."""
    z = svd_transform(svd, x)
    mean = np.asarray(x.mean(axis=0)).ravel()
    mean_sq = np.asarray(x.multiply(x).mean(axis=0)).ravel()
    return float(np.var(z, axis=0).sum() / (mean_sq - mean ** 2).sum())


def correlation_space(latent: np.ndarray) -> np.ndarray:
    """righe centrate e normalizzate: il prodotto scalare diventa la correlazione di np.corrcoef."""
    z = latent - latent.mean(axis=1, keepdims=True)
    return z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)


def load_keras_weights(path: str | Path, n_users: int, n_items: int) -> dict[str, np.ndarray]:
    """pesi del file .keras letti con h5py, senza tensorflow; i ruoli si riconoscono dalle dimensioni."""
    import h5py

    with zipfile.ZipFile(path) as z:
        raw = z.read("model.weights.h5")
    arrays: dict[str, np.ndarray] = {}
    with h5py.File(io.BytesIO(raw), "r") as f:
        f["layers"].visititems(
            lambda name, obj: arrays.__setitem__(name, obj[()]) if isinstance(obj, h5py.Dataset) else None
        )
    if n_users == n_items:
        raise ValueError("Utenti e locali hanno lo stesso numero: impossibile distinguere gli embedding.")

    def pick(shape_ok) -> np.ndarray:
        found = [a for a in arrays.values() if shape_ok(a.shape)]
        if len(found) != 1:
            raise ValueError("Il file .keras non corrisponde all'architettura del Notebook 04 "
                             "o agli indici di utenti e locali.")
        return found[0].astype(np.float32)

    user_emb = pick(lambda s: len(s) == 2 and s[0] == n_users and s[1] > 1)
    item_emb = pick(lambda s: len(s) == 2 and s[0] == n_items and s[1] > 1)
    dim = user_emb.shape[1]
    return {
        "user_emb": user_emb,
        "item_emb": item_emb,
        "user_bias": pick(lambda s: s == (n_users, 1))[:, 0],
        "item_bias": pick(lambda s: s == (n_items, 1))[:, 0],
        "k1": pick(lambda s: len(s) == 2 and s[0] == 2 * dim),
        "b1": pick(lambda s: len(s) == 1 and s[0] != 1),
        "k2": pick(lambda s: len(s) == 2 and s[1] == 1 and s[0] not in (n_users, n_items)),
        "b2": pick(lambda s: s == (1,)),
    }


def keras_predict(w: dict[str, np.ndarray], u: np.ndarray, b: np.ndarray) -> np.ndarray:
    """stesso calcolo di model.predict: prodotto scalare, bias e ramo denso (dense 32 relu, dense 1).

    il dropout in inferenza è spento, quindi non compare.
    """
    ue, ie = w["user_emb"][u], w["item_emb"][b]
    hidden = np.maximum(np.concatenate([ue, ie], axis=1) @ w["k1"] + w["b1"], 0.0)
    return (ue * ie).sum(axis=1) + w["user_bias"][u] + w["item_bias"][b] + (hidden @ w["k2"])[:, 0] + w["b2"][0]


def rmse_mae(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """errore quadratico medio (rmse) ed errore assoluto medio (mae)."""
    err = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))
