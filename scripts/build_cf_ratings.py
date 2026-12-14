"""Ricostruisce il nucleo denso di valutazioni del Notebook 04 e lo verifica sui modelli salvati.

Uso (dalla cartella del progetto):
    uv run python scripts/build_cf_ratings.py /percorso/yelp_reviews.parquet

Scrive yelp_cf_ratings.parquet (utente, locale, stelle: circa 182 mila righe,
pochi MB) accanto ad app.py. La dashboard lo usa per le raccomandazioni live
con i modelli keras_recommender.keras e svd_model.joblib.

Verifica che gli indici ricostruiti siano quelli del notebook:
- il numero di utenti e locali coincide con le dimensioni degli embedding Keras;
- RMSE e MAE ricalcolati sul test set coincidono con recommender_metrics.json;
- la varianza spiegata dalla SVD sulla matrice ricostruita coincide con quella del notebook.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cf_models as cf  # noqa: E402

TOLERANCE = 0.002


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reviews", type=Path, help="yelp_reviews.parquet prodotto dal Notebook 01")
    ap.add_argument("--out", type=Path, default=ROOT / cf.RATINGS_FILE)
    ap.add_argument("--models", type=Path, default=ROOT, help="cartella con i modelli e le metriche")
    args = ap.parse_args()

    svd = None
    svd_file = args.models / cf.SVD_FILE
    if svd_file.exists():
        import warnings

        import joblib

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # modello salvato con un'altra versione di scikit-learn
            svd = joblib.load(svd_file)
    svd_users = getattr(svd, "feature_names_in_", None)
    if svd_users is not None:
        print(f"Utenti presi da {cf.SVD_FILE}: {len(svd_users):,} (gli stessi della matrice del notebook)")

    metrics_file = args.models / "recommender_metrics.json"
    expected = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    keras_ref = expected.get("collaborative_dl_keras", {})
    keras_file = args.models / cf.KERAS_FILE

    def keras_gap(dense) -> float:
        """Scarto tra RMSE/MAE ricalcolati e quelli del notebook (inf se gli indici non tornano)."""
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

    print(f"Lettura di {args.reviews} ...")
    dense, info = cf.dense_ratings(args.reviews, users=svd_users, expected_rows=cf.DENSE_ROWS, score=keras_gap)
    print(f"Recensioni totali: {info['reviews']:,} | nucleo denso: {len(dense):,} valutazioni")
    for col, label in (("user_id", "utenti"), ("business_id", "locali")):
        if col == "user_id" and svd_users is not None:
            continue
        t = info[col]
        if t["tied_total"] > t["tied_selected"]:
            print(f"  Al confine dei {label} ci sono {t['tied_total']} a pari merito "
                  f"({t['boundary_count']} recensioni) e ne entrano {t['tied_selected']}.")
    if "tie_candidates" in info:
        print(f"  Combinazioni con esattamente {cf.DENSE_ROWS:,} valutazioni: {info['tie_candidates']}; "
              "scelta quella che riproduce le metriche Keras del notebook.")

    dense[["user_id", "business_id", "stars"]].to_parquet(args.out, index=False)
    print(f"Salvato {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")

    idx = cf.index_ratings(dense)
    n_u, n_b = len(idx["users"]), len(idx["items"])
    print(f"Utenti: {n_u:,} | locali: {n_b:,}")

    ok = len(dense) == cf.DENSE_ROWS
    print(f"Valutazioni: {len(dense):,} (notebook {cf.DENSE_ROWS:,}) -> {'OK' if ok else 'DIVERSO'}")

    if keras_file.exists():
        try:
            w = cf.load_keras_weights(keras_file, n_u, n_b)
        except ValueError as e:
            print(f"Keras: {e}")
            ok = False
        else:
            test = cf.test_split(len(dense))
            rmse, mae = cf.rmse_mae(idx["stars"][test], cf.keras_predict(w, idx["u"][test], idx["b"][test]))
            ref = expected.get("collaborative_dl_keras", {})
            same = abs(rmse - ref.get("rmse", rmse)) < TOLERANCE and abs(mae - ref.get("mae", mae)) < TOLERANCE
            ok &= same
            print(f"Keras sul test set: RMSE {rmse:.4f} (notebook {ref.get('rmse', float('nan')):.4f}) | "
                  f"MAE {mae:.4f} (notebook {ref.get('mae', float('nan')):.4f}) -> {'OK' if same else 'DIVERSO'}")
    else:
        print(f"Keras: {keras_file.name} non trovato, verifica saltata.")

    if svd is not None:
        try:
            x, _, cols = cf.utility_matrix(dense, svd_users)
        except ValueError as e:
            print(f"SVD: {e}")
            return 1
        if svd.components_.shape[1] != len(cols) or x.shape[1] != len(set(dense["user_id"])):
            print(f"SVD: il modello ha {svd.components_.shape[1]} utenti, la matrice {len(cols)} -> DIVERSO")
            ok = False
        else:
            var = cf.explained_variance_ratio(svd, x)
            ref_var = expected.get("collaborative_svd", {}).get("explained_variance", var)
            same = abs(var - ref_var) < TOLERANCE
            ok &= same
            print(f"SVD: varianza spiegata {var:.4f} (notebook {ref_var:.4f}) -> {'OK' if same else 'DIVERSO'}")

    print("Verifica superata: la dashboard userà i modelli live." if ok else
          "Verifica NON superata: gli indici non coincidono con quelli dei modelli salvati.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
