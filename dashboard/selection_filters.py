from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Filters:
    city: str
    min_stars: float
    query: str = ""
    prices: list[int] = field(default_factory=list)
    min_reviews: int = 0


def apply_filters(df: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """locali della città scelta con rating, recensioni, ricerca e fascia di prezzo richiesti.

    nella ricerca più termini separati da virgola valgono in alternativa.
    """
    sub = df[(df["city"] == f.city) & (df["stars"] >= f.min_stars) & (df["review_count"] >= f.min_reviews)]
    terms = [t.strip().lower() for t in f.query.split(",") if t.strip()]
    if terms:
        hit = np.zeros(len(sub), dtype=bool)
        for t in terms:
            hit |= sub["search_text"].str.contains(t, regex=False).to_numpy()
        sub = sub[hit]
    if f.prices:
        sub = sub[sub["price"].isin(f.prices)]
    return sub
