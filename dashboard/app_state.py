from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from dashboard.constants import CF_TOLERANCE
from dashboard.loading.catalog_and_models import load_catalog, load_models
from dashboard.loading.file_paths import find
from dashboard.loading.recommender_data import load_cf
from dashboard.selection_filters import Filters


@dataclass
class Ctx:
    df: pd.DataFrame
    is_demo: bool
    models: dict
    cf_core: dict
    keras_live: bool = False
    svd_live: bool = False
    filters: Filters | None = None
    sel: pd.DataFrame | None = None

    @property
    def sent_m(self) -> dict:
        return self.models["metrics"].get("sentiment_metrics", {})

    @property
    def rec_m(self) -> dict:
        return self.models["metrics"].get("recommender_metrics", {})

    @property
    def net_m(self) -> dict:
        return self.models["metrics"].get("network_metrics", {})

    @property
    def knn_m(self) -> dict:
        return self.rec_m.get("content_knn", {})

    @property
    def svd_m(self) -> dict:
        return self.rec_m.get("collaborative_svd", {})

    @property
    def dl_m(self) -> dict:
        return self.rec_m.get("collaborative_dl_keras", {})


def build_context() -> Ctx:
    """carica catalogo e modelli e decide se svd e keras si possono usare dal vivo.

    si usano dal vivo solo se gli indici ricostruiti riproducono le metriche del notebook 04.
    """
    catalog = find("yelp_businesses.parquet")
    df = load_catalog(str(catalog) if catalog else None)
    ctx = Ctx(df=df, is_demo=catalog is None, models=load_models(), cf_core=load_cf(df))
    k, s = ctx.cf_core["keras"], ctx.cf_core["svd"]
    ctx.keras_live = k is not None and all(
        abs(k[m] - ctx.dl_m[m]) < CF_TOLERANCE for m in ("rmse", "mae") if m in ctx.dl_m)
    ctx.svd_live = s is not None and (
        "explained_variance" not in ctx.svd_m or abs(s["var"] - ctx.svd_m["explained_variance"]) < CF_TOLERANCE)
    return ctx
