import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse.csgraph import shortest_path
from joblib import Parallel, delayed
import random
from math import ceil


# ---------------------------------------------------------------------------
# Distâncias
# ---------------------------------------------------------------------------

def precompute_distances(G):
    """Pré-calcula matriz de distâncias entre todos os pares de nós."""
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    A = nx.to_scipy_sparse_array(G, format='csr', dtype=bool)
    dist = shortest_path(csgraph=A, directed=False, unweighted=True)
    max_dist = 65535
    dist[np.isinf(dist)] = max_dist
    dist = dist.astype(np.uint16)
    return dist, idx, nodes


# ---------------------------------------------------------------------------
# Distância mínima média (vetorizada)
# ---------------------------------------------------------------------------

def avg_min_distance_fast(A, B, dist, idx, max_dist=65535):
    """Distância mínima média vetorizada com NumPy."""
    if not A or not B:
        return np.inf
    iA = np.array([idx[a] for a in A])
    iB = np.array([idx[b] for b in B])
    d = dist[np.ix_(iA, iB)]
    min_dist = np.min(d, axis=1)
    min_dist = min_dist[min_dist < max_dist]
    return np.mean(min_dist) if len(min_dist) > 0 else np.inf


# ---------------------------------------------------------------------------
# Processamento de um único par (interno ao lote)
# ---------------------------------------------------------------------------

def _process_single_pair(drug, cancer, targets, disease,
                          dist, idx, degree_map, degree_of_node,
                          n_random, base_seed):
    """Calcula d_obs e Z-score para um par droga-câncer."""
    if not targets or not disease:
        return drug, cancer, np.nan, np.nan

    d_obs = avg_min_distance_fast(targets, disease, dist, idx)
    if np.isinf(d_obs):
        return drug, cancer, d_obs, np.nan

    seed = (base_seed + hash((drug, cancer))) % (2 ** 32)
    rng = random.Random(seed)

    deg_targets = [degree_of_node[t] for t in targets]
    deg_disease = [degree_of_node[d] for d in disease]

    rand_dists = []
    for _ in range(n_random):
        rand_t = [rng.choice(degree_map[deg]) for deg in deg_targets]
        rand_d = [rng.choice(degree_map[deg]) for deg in deg_disease]
        rand_dists.append(avg_min_distance_fast(rand_t, rand_d, dist, idx))

    mean_rand = np.mean(rand_dists)
    std_rand = np.std(rand_dists, ddof=1)
    z = (d_obs - mean_rand) / std_rand if std_rand > 0 else 0.0
    return drug, cancer, d_obs, z


# ---------------------------------------------------------------------------
# Função de lote — recebe uma lista de pares e processa todos
# ---------------------------------------------------------------------------

def compute_proximity_batch(batch, dist, idx, degree_map, degree_of_node,
                             n_random, base_seed):
    """
    Processa um lote de pares (drug, cancer, targets, disease).

    Retorna uma lista de tuplas (drug, cancer, d_obs, z).
    Ao concentrar vários pares em um único worker, reduzimos o overhead de
    serialização da matriz `dist` que ocorre quando cada par é uma tarefa
    separada.
    """
    results = []
    for drug, cancer, targets, disease in batch:
        result = _process_single_pair(
            drug, cancer, targets, disease,
            dist, idx, degree_map, degree_of_node,
            n_random, base_seed
        )
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# Função principal
# ---------------------------------------------------------------------------

def compute_proximity_matrix_batched(G, P_d, P_c,
                                     n_random=100,
                                     seed=452456,
                                     batch_size=50,
                                     verbose=True,
                                     n_workers=6):
    """
    Calcula matriz de proximidade (Z-score e distância bruta) com batching.

    O processamento em lotes reduz o overhead de comunicação entre o processo
    principal e os workers: em vez de serializar a matriz `dist` uma vez por
    par, ela é serializada uma vez por lote.

    Parâmetros
    ----------
    G : networkx.Graph
        Grafo da rede PPI.
    P_d : dict
        {drug_id: [gene_id, ...]}
    P_c : dict
        {cancer_id: [gene_id, ...]}
    n_random : int
        Número de randomizações por par (default 100).
    seed : int
        Semente global para reprodutibilidade.
    batch_size : int
        Número de pares por lote (default 50).
        Valores maiores → menos overhead de IPC, mas pior balanceamento de
        carga entre workers. Recomendado: entre 20 e 100.
    verbose : bool
        Exibir progresso (via joblib verbose).
    n_workers : int
        Número de workers paralelos (default 6).

    Retorna
    -------
    Z_df : pd.DataFrame
        Matriz de Z-scores (droga × câncer).
    D_df : pd.DataFrame
        Matriz de distâncias brutas (droga × câncer).
    """
    # ------------------------------------------------------------------
    # 1. Pré-computa matriz de distâncias
    # ------------------------------------------------------------------
    print("Pré-calculando matriz de distâncias...")
    dist, idx, nodes = precompute_distances(G)
    print(f"Matriz de distâncias criada: {dist.shape}")

    # ------------------------------------------------------------------
    # 2. Mapeamento de graus
    # ------------------------------------------------------------------
    print("Construindo mapeamento de graus...")
    degree_map = {}
    degree_of_node = {}
    for node, deg in G.degree():
        degree_map.setdefault(deg, []).append(node)
        degree_of_node[node] = deg

    # ------------------------------------------------------------------
    # 3. Filtra genes presentes no grafo
    # ------------------------------------------------------------------
    node_set = set(nodes)
    drug_targets = {
        d: [g for g in genes if g in node_set]
        for d, genes in P_d.items()
    }
    cancer_genes = {
        c: [g for g in genes if g in node_set]
        for c, genes in P_c.items()
    }

    # ------------------------------------------------------------------
    # 4. Monta lista de pares válidos
    # ------------------------------------------------------------------
    pairs = [
        (d, c, targs, dis)
        for d, targs in drug_targets.items() if targs
        for c, dis in cancer_genes.items() if dis
    ]
    total_pairs = len(pairs)
    print(f"Total de pares a processar: {total_pairs}")

    # ------------------------------------------------------------------
    # 5. Divide em lotes
    # ------------------------------------------------------------------
    n_batches = ceil(total_pairs / batch_size)
    batches = [pairs[i * batch_size:(i + 1) * batch_size] for i in range(n_batches)]
    print(f"Lotes criados: {n_batches} lotes de até {batch_size} pares cada")

    # ------------------------------------------------------------------
    # 6. Processamento paralelo por lote
    # ------------------------------------------------------------------
    if verbose:
        print(f"Iniciando processamento com {n_workers} workers "
              f"e batch_size={batch_size}...")

    # joblib com memory-mapping automático para arrays NumPy grandes (dist).
    batch_results = Parallel(n_jobs=n_workers, verbose=10 if verbose else 0)(
        delayed(compute_proximity_batch)(
            batch, dist, idx, degree_map, degree_of_node, n_random, seed
        )
        for batch in batches
    )

    # ------------------------------------------------------------------
    # 7. Achata lista de lotes → lista de resultados
    # ------------------------------------------------------------------
    results = [item for batch in batch_results for item in batch]

    # ------------------------------------------------------------------
    # 8. Monta DataFrames de saída
    # ------------------------------------------------------------------
    drug_ids = list(drug_targets.keys())
    cancer_ids = list(cancer_genes.keys())
    Z_df = pd.DataFrame(index=drug_ids, columns=cancer_ids, dtype=float)
    D_df = pd.DataFrame(index=drug_ids, columns=cancer_ids, dtype=float)

    for drug, cancer, d_obs, z in results:
        D_df.loc[drug, cancer] = d_obs
        Z_df.loc[drug, cancer] = z

    return Z_df, D_df