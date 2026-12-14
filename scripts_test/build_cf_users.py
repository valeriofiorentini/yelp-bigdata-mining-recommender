from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
from loguru import logger

from dashboard.loading.file_paths import DATA_DIR, MODELS_DIR
from dashboard.ml import collaborative_filtering as cf
from scripts_test.common import setup_logging

OUT_FILE = "yelp_cf_users.parquet"


def _wanted_users() -> set[str] | None:
    """utenti del modello collaborativo più gli influencer della rete del notebook 02."""
    ratings = DATA_DIR / cf.RATINGS_FILE
    if not ratings.exists():
        return None
    wanted = set(pl.read_parquet(ratings, columns=["user_id"])["user_id"].unique().to_list())
    net = MODELS_DIR / "network_metrics.json"
    if net.exists():
        wanted |= {d["user_id"] for d in json.loads(net.read_text()).get("top_influencers", [])}
    return wanted


def _friend_count(schema) -> pl.Expr:
    """numero di amici: nel json di yelp «friends» è una stringa "id1, id2, ..." o "None", a volte una lista."""
    if isinstance(schema.get("friends"), pl.List):
        return pl.col("friends").list.len().fill_null(0)
    friends = pl.col("friends").cast(pl.Utf8).fill_null("")
    no_friends = friends.str.strip_chars().is_in(["", "None"])
    return pl.when(no_friends).then(0).otherwise(friends.str.count_matches(",") + 1)


def main() -> int:
    """estrae nome, fan, amici e anzianità degli utenti del modello collaborativo da yelp_users.parquet.

    utilizzare (dopo scripts_test.build_cf_ratings): uv run python -m scripts_test.build_cf_users /percorso/yelp_users.parquet

    yelp_users.parquet pesa quasi 2 GB per via delle liste di amici: qui si leggono solo gli utenti
    che servono, si contano gli amici invece di copiarli e si scrive data/yelp_cf_users.parquet.
    """
    setup_logging()
    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("users", type=Path, help="yelp_users.parquet prodotto dal notebook 01")
    ap.add_argument("--out", type=Path, default=DATA_DIR / OUT_FILE)
    args = ap.parse_args()

    wanted = _wanted_users()
    if wanted is None:
        logger.error(f"manca data/{cf.RATINGS_FILE}: esegui prima scripts_test.build_cf_ratings")
        return 1
    lf = pl.scan_parquet(args.users)
    profiles = (
        lf.filter(pl.col("user_id").is_in(list(wanted)))
        .select(
            "user_id", "name", "review_count", "fans", "useful", "funny", "cool", "average_stars",
            pl.col("yelping_since").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int32, strict=False).alias("since_year"),
            _friend_count(lf.collect_schema()).cast(pl.Int64).alias("n_friends"),
        )
        .collect(engine="streaming")
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    profiles.write_parquet(args.out)
    logger.info(f"profili trovati: {profiles.height:,} su {len(wanted):,} utenti richiesti")
    logger.info(f"salvato {args.out} ({args.out.stat().st_size / 1e3:.0f} KB)")
    for r in profiles.sort("fans", descending=True).head(5).iter_rows(named=True):
        logger.info(f"{r['name']}: {r['fans']:,} fan, {r['n_friends']:,} amici, {r['review_count']:,} recensioni, "
                    f"su yelp dal {r['since_year']}")
    return 0 if profiles.height else 1


if __name__ == "__main__":
    raise SystemExit(main())
