from __future__ import annotations

import argparse
import heapq
import json
import platform
import statistics
import time
from datetime import date
from pathlib import Path

import networkx as nx
import polars as pl
from loguru import logger

from dashboard.loading.file_paths import MODELS_DIR
from scripts_test.common import setup_logging

METRICS = MODELS_DIR / "network_metrics.json"


def build_friendship_graph(users_df, sample_limit=1500):
    """grafo di amicizie tra gli utenti più attivi (notebook 02, sezione 6)."""
    candidates = (
        users_df.sort("review_count", descending=True)
        .head(sample_limit)
        .to_pandas()
    )
    user_set = set(candidates['user_id'])

    G = nx.Graph()
    for uid in user_set:
        G.add_node(uid)

    for _, row in candidates.iterrows():
        uid = row['user_id']
        friends = str(row.get('friends', '')).split(',')
        for fr in friends:
            fr = fr.strip()
            if fr in user_set and fr != uid:
                G.add_edge(uid, fr)

    return G


def analyse(G):
    """degree centrality, sottografo degli influencer e comunità louvain (notebook 02, sezione 6)."""
    deg_cent = nx.degree_centrality(G)
    top_influencers = heapq.nlargest(15, deg_cent, key=deg_cent.get)

    sub_nodes = set(top_influencers)
    for inf in top_influencers:
        sub_nodes.update(list(G.neighbors(inf))[:10])
    sub_G = G.subgraph(sub_nodes).copy()
    sub_G.remove_nodes_from(list(nx.isolates(sub_G)))

    try:
        import community as community_louvain
        partition = community_louvain.best_partition(sub_G)
    except Exception:
        comms = list(nx.algorithms.community.greedy_modularity_communities(sub_G))
        partition = {n: idx for idx, c in enumerate(comms) for n in c}
    num_comms = len(set(partition.values())) if partition else 1
    return deg_cent, top_influencers, num_comms


def suggest_friends(graph, user_id, top_k=3):
    """amici degli amici non ancora collegati, ordinati per amici in comune (notebook 02, sezione 7)."""
    if user_id not in graph:
        return []
    user_friends = set(graph.neighbors(user_id))
    suggestions = {}
    for friend in user_friends:
        for fof in graph.neighbors(friend):
            if fof != user_id and fof not in user_friends:
                suggestions[fof] = suggestions.get(fof, 0) + 1
    return sorted(suggestions.items(), key=lambda x: x[1], reverse=True)[:top_k]


def cpu_name() -> str:
    """nome del processore, per sapere dove sono stati misurati i tempi."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _timed_runs(df_users, runs: int):
    """costruzione e analisi del grafo ripetute runs volte, con i tempi di ogni esecuzione."""
    train, comms = [], []
    for i in range(runs):
        t0 = time.perf_counter()
        G = build_friendship_graph(df_users, sample_limit=1000)
        t1 = time.perf_counter()
        deg_cent, top_influencers, num_comms = analyse(G)
        t2 = time.perf_counter()
        train.append(t2 - t0)
        comms.append(num_comms)
        logger.info(f"esecuzione {i + 1}: grafo {t1 - t0:.2f} s + analisi {t2 - t1:.2f} s = {t2 - t0:.2f} s, "
                    f"{num_comms} comunità")
    return G, deg_cent, top_influencers, train, comms


def _same_graph(G, deg_cent, top_influencers, comms, ref: dict) -> bool:
    """nodi, archi, densità e influencer devono essere quelli del notebook.

    a parità di centralità l'ordine degli influencer può cambiare, quindi si confrontano utenti e valori.
    """
    ok = True
    for name, got, want in [("nodi", G.number_of_nodes(), ref["num_nodes"]),
                            ("archi", G.number_of_edges(), ref["num_edges"])]:
        (logger.success if got == want else logger.error)(f"{name}: {got:,} (notebook {want:,})")
        ok &= got == want
    dens_ok = abs(nx.density(G) - ref["density"]) < 1e-9
    (logger.success if dens_ok else logger.error)(f"densità: {nx.density(G):.5f} (notebook {ref['density']:.5f})")
    ok &= dens_ok
    want_inf = {d["user_id"]: d["degree_centrality"] for d in ref["top_influencers"]}
    got_vals = sorted((deg_cent[u] for u in top_influencers[:10]), reverse=True)
    inf_ok = (all(abs(deg_cent.get(u, -1) - c) < 1e-12 for u, c in want_inf.items())
              and all(abs(a - b) < 1e-12 for a, b in zip(got_vals, sorted(want_inf.values(), reverse=True))))
    (logger.success if inf_ok else logger.error)("10 influencer e centralità uguali al notebook")
    ok &= inf_ok
    logger.info(f"comunità nel sottografo (louvain è casuale): {sorted(set(comms))}, "
                f"notebook {ref['num_communities']}")
    return ok


def _latency(G, top_influencers) -> list[float]:
    """millisecondi per un suggerimento di amicizia, uno per ogni nodo del grafo."""
    lat = []
    for u in G.nodes():
        t = time.perf_counter()
        suggest_friends(G, u, top_k=3)
        lat.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    for _ in range(20):
        recs = suggest_friends(G, top_influencers[0], top_k=3)
    infl_ms = (time.perf_counter() - t) / 20 * 1000
    logger.info(f"suggerimento di amicizia: mediana {statistics.median(lat):.2f} ms su {len(lat):,} utenti; "
                f"per l'influencer {top_influencers[0]} {infl_ms:.2f} ms -> {recs}")
    return lat


def main() -> int:
    """misura i tempi della social network analysis del notebook 02, che il notebook non registra.

    utilizzare: uv run python -m scripts_test.time_network /percorso/yelp_users.parquet [--runs 5]

    riesegue lo stesso codice del notebook 02 (sezioni 6 e 7) sugli stessi dati e, solo se il grafo
    coincide con models/network_metrics.json, ci scrive train_time_s (grafo, centralità e louvain,
    mediana di --runs esecuzioni, senza il caricamento del parquet), infer_time_ms (un suggerimento
    di amicizia, mediana su tutti i nodi) e timing (dove sono stati misurati).
    """
    setup_logging()
    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("users", type=Path, help="yelp_users.parquet prodotto dal notebook 01")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    ref = json.loads(METRICS.read_text())
    logger.info("caricamento di yelp_users.parquet (escluso dai tempi, come nel notebook)")
    t = time.perf_counter()
    df_users = pl.read_parquet(args.users)
    logger.info(f"{df_users.height:,} utenti in {time.perf_counter() - t:.1f} s")

    G, deg_cent, top_influencers, train, comms = _timed_runs(df_users, args.runs)
    if not _same_graph(G, deg_cent, top_influencers, comms, ref):
        logger.error("il grafo non coincide con quello del notebook: tempi non salvati")
        return 1
    lat = _latency(G, top_influencers)

    ref["train_time_s"] = round(statistics.median(train), 4)
    ref["train_runs_s"] = [round(x, 4) for x in train]
    ref["infer_time_ms"] = round(statistics.median(lat), 4)
    ref["timing"] = {
        "source": "scripts_test/time_network.py: stesso codice e stessi dati del Notebook 02, rieseguiti in locale",
        "runs": args.runs, "cpu": cpu_name(), "python": platform.python_version(),
        "networkx": nx.__version__, "polars": pl.__version__, "date": date.today().isoformat(),
    }
    METRICS.write_text(json.dumps(ref, indent=2, ensure_ascii=False))
    logger.success(f"salvato in {METRICS.name}: train_time_s {ref['train_time_s']} s, "
                   f"infer_time_ms {ref['infer_time_ms']} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
