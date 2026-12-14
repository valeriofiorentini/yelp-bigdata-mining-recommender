"""Misura i tempi della Social Network Analysis del Notebook 02, che il notebook non registra.

Uso (dalla cartella del progetto):
    uv run python scripts/time_network.py /percorso/yelp_users.parquet [--runs 5]

Riesegue lo stesso codice del Notebook 02 (sezioni 6 e 7) sugli stessi dati e controlla
che il grafo coincida con network_metrics.json (nodi, archi, densità, influencer).
Solo se il controllo passa scrive in network_metrics.json:
  - train_time_s: costruzione del grafo + degree centrality + sottografo + Louvain
    (mediana di --runs esecuzioni, tutte in train_runs_s; il caricamento del parquet è escluso,
    come negli altri notebook);
  - infer_time_ms: un suggerimento di amicizia (suggest_friends), mediana su tutti i nodi del grafo;
  - timing: da dove vengono i tempi (questo PC, non Colab).
"""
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

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "network_metrics.json"


# --- Codice del Notebook 02, sezione 6 (senza i grafici) ---------------------------
def build_friendship_graph(users_df, sample_limit=1500):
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


# --- Codice del Notebook 02, sezione 7 -----------------------------------------------
def suggest_friends(graph, user_id, top_k=3):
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
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("users", type=Path, help="yelp_users.parquet prodotto dal Notebook 01")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    ref = json.loads(METRICS.read_text())
    print("Caricamento di yelp_users.parquet (escluso dai tempi, come nel notebook)...")
    t = time.perf_counter()
    df_users = pl.read_parquet(args.users)
    print(f"  {df_users.height:,} utenti in {time.perf_counter() - t:.1f} s")

    train, comms = [], []
    for i in range(args.runs):
        t0 = time.perf_counter()
        G = build_friendship_graph(df_users, sample_limit=1000)
        t1 = time.perf_counter()
        deg_cent, top_influencers, num_comms = analyse(G)
        t2 = time.perf_counter()
        train.append(t2 - t0)
        comms.append(num_comms)
        print(f"  esecuzione {i + 1}: grafo {t1 - t0:.2f} s + analisi {t2 - t1:.2f} s = {t2 - t0:.2f} s, "
              f"{num_comms} comunità")

    # Controllo: lo stesso grafo del notebook
    ok = True
    checks = [("nodi", G.number_of_nodes(), ref["num_nodes"]), ("archi", G.number_of_edges(), ref["num_edges"])]
    for name, got, want in checks:
        print(f"  {name}: {got:,} (notebook {want:,}) {'OK' if got == want else 'DIVERSO'}")
        ok &= got == want
    dens_ok = abs(nx.density(G) - ref["density"]) < 1e-9
    print(f"  densità: {nx.density(G):.5f} (notebook {ref['density']:.5f}) {'OK' if dens_ok else 'DIVERSA'}")
    ok &= dens_ok
    # a parità di centralità l'ordine può cambiare: si confrontano i valori e gli utenti
    want_inf = {d["user_id"]: d["degree_centrality"] for d in ref["top_influencers"]}
    got_vals = sorted((deg_cent[u] for u in top_influencers[:10]), reverse=True)
    inf_ok = (all(abs(deg_cent.get(u, -1) - c) < 1e-12 for u, c in want_inf.items())
              and all(abs(a - b) < 1e-12 for a, b in zip(got_vals, sorted(want_inf.values(), reverse=True))))
    print(f"  10 influencer e centralità: {'OK' if inf_ok else 'DIVERSI'}")
    ok &= inf_ok
    print(f"  comunità nel sottografo (Louvain è casuale): {sorted(set(comms))}, notebook {ref['num_communities']}")
    if not ok:
        print("Il grafo non coincide con quello del notebook: tempi non salvati.")
        return 1

    # Latenza: un suggerimento di amicizia per ogni nodo del grafo
    lat = []
    for u in G.nodes():
        t = time.perf_counter()
        suggest_friends(G, u, top_k=3)
        lat.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    for _ in range(20):
        recs = suggest_friends(G, top_influencers[0], top_k=3)
    infl_ms = (time.perf_counter() - t) / 20 * 1000
    print(f"  suggerimento di amicizia: mediana {statistics.median(lat):.2f} ms su {len(lat):,} utenti; "
          f"per l'influencer {top_influencers[0]} {infl_ms:.2f} ms -> {recs}")

    ref["train_time_s"] = round(statistics.median(train), 4)
    ref["train_runs_s"] = [round(x, 4) for x in train]
    ref["infer_time_ms"] = round(statistics.median(lat), 4)
    ref["timing"] = {
        "source": "scripts/time_network.py: stesso codice e stessi dati del Notebook 02, rieseguiti in locale",
        "runs": args.runs, "cpu": cpu_name(), "python": platform.python_version(),
        "networkx": nx.__version__, "polars": pl.__version__, "date": date.today().isoformat(),
    }
    METRICS.write_text(json.dumps(ref, indent=2, ensure_ascii=False))
    print(f"Salvato in {METRICS.name}: train_time_s {ref['train_time_s']} s, infer_time_ms {ref['infer_time_ms']} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
