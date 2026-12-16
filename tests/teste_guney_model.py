"""
Teste do modelo de Guney (proximidade na rede PPI).

Pseudocódigo:
    carregar dados (ppi, drug_targets, cancer, repoDB)
    gerar grafo com a ppi
    construir associações droga->targets e câncer->genes
    para cada par droga-doença calcular proximidade (z-score)
    colocar os valores numa matriz Z (DataFrame)
    para cada doença, ordenar as drogas por proximidade e filtrar as proximais
    guardar as listas num dicionário de rankings
    calcular AUC por câncer usando Z e o ground truth do RepoDB
    calcular recall@K usando os rankings
"""
import os

import numpy as np
import pandas as pd

from data.loader import load_data
from evaluation.ground_truth import build_ground_truth
from evaluation.ranking import build_ranking_dict
from evaluation.metrics import auc_per_cancer_from_Z, recall_at_k
from features.matrices import build_association_dict
from graph.diffusion import build_graph
from models.GuneyModel import compute_proximity_matrix_batched
from utils.model_io import save_pickle

# -----------------------------------------------------------------------------
# Configurações
# -----------------------------------------------------------------------------
PATHS = {
    "ppi": os.path.join("data", "dadosPreProcessamento", "DadosIC- PPI_gysi.csv"),
    "drug_targets": os.path.join("data", "dadosPreProcessamento", "DadosIC- drug_targets.csv"),
    "cancer": os.path.join("data", "dadosPreProcessamento", "DadosICcancer_filtrado.csv"),
    "repo": os.path.join("data", "dadosPreProcessamento", "repoDB.csv"),
}

RESULTS_DIR = os.path.join("results", "resultadoMatrizModeloGuney")
Z_CSV = os.path.join(RESULTS_DIR, "matriz_Z_resultados.csv")
D_CSV = os.path.join(RESULTS_DIR, "matriz_D_resultados.csv")

PROXIMAL_THRESHOLD = -0.15  # threshold usado por Guney no artigo original
RECALL_KS = [10, 20, 50]

# Se True, recalcula as matrizes Z e D (demorado); se False, lê o CSV já salvo.
RECOMPUTE_MATRICES = False


def main():
    # 1. Dados e grafo
    ppi, drug_targets, cancer, repo = load_data(PATHS)
    G = build_graph(ppi)

    # 2. Dicionários de associação: chave = id (droga/doença), valor = lista de genes
    P_d = build_association_dict(drug_targets, "drugbank_id", "entrez_id")
    P_c = build_association_dict(cancer, "diseaseid", "geneid")

    # 3. Ground truth (RepoDB, apenas aprovados)
    truth = build_ground_truth(repo, status_filter="approved")

    # 4. Matrizes de proximidade (Z) e distância (D)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if RECOMPUTE_MATRICES or not os.path.exists(Z_CSV):
        Z_df, D_df = compute_proximity_matrix_batched(
            G, P_d, P_c,
            n_random=1000,
            seed=452456,
            batch_size=100,
            verbose=True,
            n_workers=6,
        )
        Z_df.to_csv(Z_CSV)
        D_df.to_csv(D_CSV)
    else:
        Z_df = pd.read_csv(Z_CSV, index_col=0)

    # 5. Ranking (apenas drogas proximais)
    rankings = build_ranking_dict(Z_df, proximal_threshold=PROXIMAL_THRESHOLD)

    # 6. Limpeza de NaN para o cálculo da AUC
    # Remove drogas com menos de 50% das células preenchidas e zera o restante
    Z_df_clean = Z_df.dropna(axis=0, thresh=Z_df.shape[1] * 0.5)
    print(f"Drogas antes: {Z_df.shape[0]}")
    print(f"Drogas depois: {Z_df_clean.shape[0]}")

    Z_df_clean = Z_df_clean.fillna(0)
    print(f"\nNaN restantes: {Z_df_clean.isna().sum().sum()}")

    # 7. Avaliação
    aucs = auc_per_cancer_from_Z(Z_df_clean, truth)

    recall_dict = {}
    for k in RECALL_KS:
        recall_dict[k] = recall_at_k(rankings, truth, k)

    # 8. Salvar resultados
    save_pickle(rankings, os.path.join(RESULTS_DIR, "rankingsGuney.pkl"))
    save_pickle(aucs, os.path.join(RESULTS_DIR, "aucsGuney.pkl"))
    save_pickle(recall_dict, os.path.join(RESULTS_DIR, "recallGuney.pkl"))

    print("\n=== AUC ===")
    print(f"Média:         {np.mean(aucs):.4f}")
    print(f"Mediana:       {np.median(aucs):.4f}")
    print(f"Desvio padrão: {np.std(aucs):.4f}")
    for k, recalls in recall_dict.items():
        print(f"\n=== Recall@{k} ===")
        print(f"Média:         {np.mean(recalls):.4f}")
        print(f"Mediana:       {np.median(recalls):.4f}")
        print(f"Desvio padrão: {np.std(recalls):.4f}")


if __name__ == "__main__":
    # O guard é necessário porque n_workers > 1 usa multiprocessing (no Windows,
    # sem ele cada processo filho reexecutaria o script inteiro).
    main()
