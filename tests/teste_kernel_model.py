"""
Teste do modelo baseline por Kernel de difusão.

Score(droga, câncer) = máximo do kernel K entre os targets da droga
e os genes associados ao câncer.

Interpretação das métricas:
    - AUC: o modelo dá pontuações mais altas a associações já conhecidas?
      (AUC > 0.5 indica que o modelo não é aleatório)
    - Recall@K: fração das drogas conhecidas para um câncer que aparecem
      entre as K primeiras recomendações do modelo.
"""
import os

import matplotlib
matplotlib.use("Agg")  # salva as figuras sem precisar de janela; remova para exibir
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns  # pip install seaborn

from data.loader import load_data
from evaluation.ground_truth import build_ground_truth
from evaluation.metrics import auc_per_cancer, recall_at_k
from features.matrices import build_association_dict
from graph.diffusion import build_graph, compute_diffusion_matrix
from utils.io import save_pickle, load_pickle

# -----------------------------------------------------------------------------
# Configurações
# -----------------------------------------------------------------------------
PATHS = {
    "ppi": os.path.join("data", "dadosPreProcessamento", "DadosIC- PPI_gysi.csv"),
    "drug_targets": os.path.join("data", "dadosPreProcessamento", "DadosIC- drug_targets.csv"),
    "cancer": os.path.join("data", "dadosPreProcessamento", "DadosICcancer_filtrado.csv"),
    "repo": os.path.join("data", "dadosPreProcessamento", "repoDB.csv"),
}

RESULTS_DIR = os.path.join("results", "ResultadoKernel")
RECALL_KS = [10, 20, 50]


def compute_scores(K, node_index, P_d, P_c):
    """Matriz (drogas x cânceres) com o score máximo do kernel entre os genes."""
    drug_names = list(P_d.keys())
    cancer_names = list(P_c.keys())
    scores = np.zeros((len(drug_names), len(cancer_names)))

    for i, drug in enumerate(drug_names):
        # Índices dos targets da droga na matriz K (ignora genes ausentes na rede)
        idx_d = [node_index[g] for g in P_d[drug] if g in node_index]
        if not idx_d:
            continue

        for j, cancer in enumerate(cancer_names):
            idx_c = [node_index[g] for g in P_c[cancer] if g in node_index]
            if not idx_c:
                continue

            sub_k = K[np.ix_(idx_d, idx_c)]
            scores[i, j] = np.max(sub_k)

    return scores, drug_names, cancer_names


def build_rankings(scores, drug_names, cancer_names):
    """Dicionário {câncer: DataFrame(drugbank_id, score)} ordenado por score."""
    rankings = {}
    for j, cancer in enumerate(cancer_names):
        df = pd.DataFrame({"drugbank_id": drug_names, "score": scores[:, j]})
        rankings[cancer] = df.sort_values("score", ascending=False).reset_index(drop=True)
    return rankings


def make_plots(aucs, recall_dict):
    df_auc = pd.DataFrame({"AUC": aucs})
    df_recall = pd.DataFrame({f"Recall@{k}": recall_dict[k] for k in RECALL_KS})

    # Boxplot da AUC
    plt.figure(figsize=(6, 5))
    sns.boxplot(y=df_auc["AUC"], color="lightblue")
    sns.stripplot(y=df_auc["AUC"], color="darkblue", alpha=0.6, jitter=True)
    plt.title("Distribuição de AUC por câncer (Baseline Kernel)")
    plt.ylabel("AUC")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "boxplot_auc_baseline.png"), dpi=300)
    plt.close()

    # Boxplot do Recall@K
    df_melted = df_recall.melt(var_name="Top K", value_name="Recall")
    plt.figure(figsize=(8, 6))
    sns.boxplot(x="Top K", y="Recall", data=df_melted, hue="Top K",
                palette="Set2", legend=False)
    sns.stripplot(x="Top K", y="Recall", data=df_melted,
                  color="black", alpha=0.5, jitter=True)
    plt.title("Distribuição de Recall@K por câncer (Baseline Kernel)")
    plt.ylabel("Recall")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "boxplot_recall_baseline.png"), dpi=300)
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Dados, grafo e kernel de difusão
    ppi, drug_targets, cancer, repo_db = load_data(PATHS)
    G = build_graph(ppi)
    K, nodes, node_index = compute_diffusion_matrix(G)

    # 2. Associações e scores
    P_d = build_association_dict(drug_targets, "drugbank_id", "entrez_id")
    P_c = build_association_dict(cancer, "diseaseid", "geneid")
    scores, drug_names, cancer_names = compute_scores(K, node_index, P_d, P_c)

    # 3. Rankings
    rankings_baseline = build_rankings(scores, drug_names, cancer_names)

    cancer_exemplo = cancer_names[0]
    print(f"Top 10 drogas para {cancer_exemplo}:")
    for _, row in rankings_baseline[cancer_exemplo].head(10).iterrows():
        print(f"{row['drugbank_id']}: {row['score']:.4f}")

    # 4. Validação com o RepoDB
    truth = build_ground_truth(repo_db, status_filter="approved")
    aucs_baseline = auc_per_cancer(scores, drug_names, cancer_names, truth)

    recall_dict = {}
    for k in RECALL_KS:
        recall_dict[k] = recall_at_k(rankings_baseline, truth, k)

    # 5. Salvar resultados
    save_pickle(K, os.path.join(RESULTS_DIR, "kernel.pkl"))
    save_pickle(aucs_baseline, os.path.join(RESULTS_DIR, "aucs_baseline.pkl"))
    save_pickle(rankings_baseline, os.path.join(RESULTS_DIR, "rankings_baseline.pkl"))
    save_pickle(recall_dict, os.path.join(RESULTS_DIR, "recall_dict.pkl"))

    # 6. Gráficos e estatísticas
    make_plots(aucs_baseline, recall_dict)

    print("\n=== AUC ===")
    print(f"Média:         {np.mean(aucs_baseline):.4f}")
    print(f"Mediana:       {np.median(aucs_baseline):.4f}")
    print(f"Desvio padrão: {np.std(aucs_baseline):.4f}")

    for k, recalls in recall_dict.items():
        print(f"\n=== Recall@{k} ===")
        print(f"Média:         {np.mean(recalls):.4f}")
        print(f"Mediana:       {np.median(recalls):.4f}")
        print(f"Desvio padrão: {np.std(recalls):.4f}")


if __name__ == "__main__":
    main()
