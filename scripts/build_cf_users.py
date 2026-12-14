"""Estrae i profili degli utenti del modello collaborativo da yelp_users.parquet.

Uso (dalla cartella del progetto, dopo build_cf_ratings.py):
    uv run python scripts/build_cf_users.py /percorso/yelp_users.parquet

yelp_users.parquet (Notebook 01) pesa quasi 2 GB per via delle liste di amici.
Questo script legge solo gli utenti di yelp_cf_ratings.parquet e gli influencer
del Notebook 02, conta gli amici invece di copiarli e scrive yelp_cf_users.parquet
(poche centinaia di KB) accanto ad app.py. La dashboard lo usa per mostrare nome,
fan, amici e anzianità degli utenti.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cf_models as cf  # noqa: E402

OUT_FILE = "yelp_cf_users.parquet"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("users", type=Path, help="yelp_users.parquet prodotto dal Notebook 01")
    ap.add_argument("--out", type=Path, default=ROOT / OUT_FILE)
    args = ap.parse_args()

    ratings = ROOT / cf.RATINGS_FILE
    if not ratings.exists():
        print(f"Manca {cf.RATINGS_FILE}: esegui prima scripts/build_cf_ratings.py")
        return 1
    wanted = set(pl.read_parquet(ratings, columns=["user_id"])["user_id"].unique().to_list())
    net = ROOT / "network_metrics.json"
    if net.exists():
        wanted |= {d["user_id"] for d in json.loads(net.read_text()).get("top_influencers", [])}

    lf = pl.scan_parquet(args.users)
    schema = lf.collect_schema()
    # nel JSON di Yelp "friends" è una stringa "id1, id2, ..." oppure "None"; si accetta anche una lista
    if isinstance(schema.get("friends"), pl.List):
        n_friends = pl.col("friends").list.len().fill_null(0)
    else:
        friends = pl.col("friends").cast(pl.Utf8).fill_null("")
        no_friends = friends.str.strip_chars().is_in(["", "None"])
        n_friends = pl.when(no_friends).then(0).otherwise(friends.str.count_matches(",") + 1)
    profiles = (
        lf.filter(pl.col("user_id").is_in(list(wanted)))
        .select(
            "user_id", "name", "review_count", "fans", "useful", "funny", "cool", "average_stars",
            pl.col("yelping_since").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int32, strict=False).alias("since_year"),
            n_friends.cast(pl.Int64).alias("n_friends"),
        )
        .collect(engine="streaming")
    )
    profiles.write_parquet(args.out)
    print(f"Profili trovati: {profiles.height:,} su {len(wanted):,} utenti richiesti")
    print(f"Salvato {args.out} ({args.out.stat().st_size / 1e3:.0f} KB)")
    top = profiles.sort("fans", descending=True).head(5)
    for r in top.iter_rows(named=True):
        print(f"  {r['name']}: {r['fans']:,} fan, {r['n_friends']:,} amici, {r['review_count']:,} recensioni, "
              f"su Yelp dal {r['since_year']}")
    return 0 if profiles.height else 1


if __name__ == "__main__":
    raise SystemExit(main())
