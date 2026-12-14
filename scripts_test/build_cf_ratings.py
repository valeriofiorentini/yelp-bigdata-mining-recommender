from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
from loguru import logger

from dashboard.loading.file_paths import DATA_DIR, MODELS_DIR
from dashboard.ml import collaborative_filtering as cf
from scripts_test.common import setup_logging

TOLERANCE = 0.002


def _load_svd(models: Path):
    """modello svd del notebook 04, se c'è; gli avvisi sulla versione di scikit-learn sono superflui."""
    svd_file = models / cf.SVD_FILE
    if not svd_file.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(svd_file)


def _keras_gap(keras_file: Path, keras_ref: dict):
    """funzione che misura lo scarto tra rmse/mae ricalcolati e quelli del notebook (inf se gli indici non tornano)."""
    def gap(dense) -> float:
        if not keras_file.exists() or "rmse" not in keras_ref:
            return 0.0
        idx = cf.index_ratings(dense)
        try:
            w = cf.load_keras_weights(keras_file, len(idx["users"]), len(idx["items"]))
        except ValueError:
            return float("inf")
        test = cf.test_split(len(dense))
        rmse, mae = cf.rmse_mae(idx["stars"][test], cf.keras_predict(w, idx["u"][test], idx["b"][test]))
        return abs(rmse - keras_ref["rmse"]) + abs(mae - keras_ref["mae"])
    return gap


def _log_ties(info: dict, skip_users: bool) -> None:
    """quanti utenti e locali erano a pari merito al confine della selezione."""
    for col, label in (("user_id", "utenti"), ("business_id", "locali")):
        if col == "user_id" and skip_users:
            continue
        t = info[col]
        if t["tied_total"] > t["tied_selected"]:
            logger.info(f"al confine dei {label} ci sono {t['tied_total']} a pari merito "
                        f"({t['boundary_count']} recensioni) e ne entrano {t['tied_selected']}")
    if "tie_candidates" in info:
        logger.info(f"combinazioni con esattamente {cf.DENSE_ROWS:,} valutazioni: {info['tie_candidates']}; "
                    "scelta quella che riproduce le metriche keras del notebook")


def _check_keras(keras_file: Path, dense, idx: dict, ref: dict) -> bool:
    """rmse e mae ricalcolati sul test set devono coincidere con quelli del notebook."""
    if not keras_file.exists():
        logger.warning(f"{keras_file.name} non trovato, verifica keras saltata")
        return True
    try:
        w = cf.load_keras_weights(keras_file, len(idx["users"]), len(idx["items"]))
    except ValueError as e:
        logger.error(f"keras: {e}")
        return False
    test = cf.test_split(len(dense))
    rmse, mae = cf.rmse_mae(idx["stars"][test], cf.keras_predict(w, idx["u"][test], idx["b"][test]))
    same = abs(rmse - ref.get("rmse", rmse)) < TOLERANCE and abs(mae - ref.get("mae", mae)) < TOLERANCE
    log = logger.success if same else logger.error
    log(f"keras sul test set: rmse {rmse:.4f} (notebook {ref.get('rmse', float('nan')):.4f}), "
        f"mae {mae:.4f} (notebook {ref.get('mae', float('nan')):.4f})")
    return same


def _check_svd(svd, dense, svd_users, ref_var: float | None) -> bool:
    """la varianza spiegata sulla matrice ricostruita deve coincidere con quella del notebook."""
    try:
        x, _, cols = cf.utility_matrix(dense, svd_users)
    except ValueError as e:
        logger.error(f"svd: {e}")
        return False
    if svd.components_.shape[1] != len(cols) or x.shape[1] != len(set(dense["user_id"])):
        logger.error(f"svd: il modello ha {svd.components_.shape[1]} utenti, la matrice {len(cols)}")
        return False
    var = cf.explained_variance_ratio(svd, x)
    ref_var = var if ref_var is None else ref_var
    same = abs(var - ref_var) < TOLERANCE
    (logger.success if same else logger.error)(f"svd: varianza spiegata {var:.4f} (notebook {ref_var:.4f})")
    return same


def main() -> int:
    """ricostruisce il nucleo denso di valutazioni del notebook 04 e lo verifica sui modelli salvati.

    utilizzare: uv run python -m scripts_test.build_cf_ratings /percorso/yelp_reviews.parquet

    scrive data/yelp_cf_ratings.parquet (circa 182 mila righe utente, locale, stelle), che la dashboard
    usa per le raccomandazioni dal vivo con keras_recommender.keras e svd_model.joblib. controlla che
    utenti e locali tornino con gli embedding keras, che rmse e mae coincidano con
    recommender_metrics.json e che la varianza spiegata della svd sia quella del notebook.
    """
    setup_logging()
    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reviews", type=Path, help="yelp_reviews.parquet prodotto dal notebook 01")
    ap.add_argument("--out", type=Path, default=DATA_DIR / cf.RATINGS_FILE)
    ap.add_argument("--models", type=Path, default=MODELS_DIR, help="cartella con i modelli e le metriche")
    args = ap.parse_args()

    svd = _load_svd(args.models)
    svd_users = getattr(svd, "feature_names_in_", None)
    if svd_users is not None:
        logger.info(f"utenti presi da {cf.SVD_FILE}: {len(svd_users):,} (gli stessi della matrice del notebook)")
    metrics_file = args.models / "recommender_metrics.json"
    expected = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    keras_file = args.models / cf.KERAS_FILE
    keras_ref = expected.get("collaborative_dl_keras", {})

    logger.info(f"lettura di {args.reviews}")
    dense, info = cf.dense_ratings(args.reviews, users=svd_users, expected_rows=cf.DENSE_ROWS,
                                   score=_keras_gap(keras_file, keras_ref))
    logger.info(f"recensioni totali: {info['reviews']:,}, nucleo denso: {len(dense):,} valutazioni")
    _log_ties(info, skip_users=svd_users is not None)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    dense[["user_id", "business_id", "stars"]].to_parquet(args.out, index=False)
    logger.info(f"salvato {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")

    idx = cf.index_ratings(dense)
    logger.info(f"utenti: {len(idx['users']):,}, locali: {len(idx['items']):,}")
    ok = len(dense) == cf.DENSE_ROWS
    (logger.success if ok else logger.error)(f"valutazioni: {len(dense):,} (notebook {cf.DENSE_ROWS:,})")
    ok &= _check_keras(keras_file, dense, idx, keras_ref)
    if svd is not None:
        ok &= _check_svd(svd, dense, svd_users, expected.get("collaborative_svd", {}).get("explained_variance"))

    if ok:
        logger.success("verifica superata: la dashboard userà i modelli dal vivo")
    else:
        logger.error("verifica non superata: gli indici non coincidono con quelli dei modelli salvati")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
