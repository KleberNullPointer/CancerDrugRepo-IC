from data.loader import load_data
from graph.diffusion import build_graph, compute_diffusion_matrix
from features.matrices import *
from models.nmf import *
from evaluation.ground_truth import build_ground_truth
from evaluation.ranking import *
from evaluation.metrics import *

from utils.io import *
from utils.logger import setup_logger
from utils.model_io import save_model
import numpy as np
from utils.io import *
from visualization.plots import *
import pandas as pd


# caminhos
paths = {
    "ppi": "data\\dadosPreProcessamento\\DadosIC- PPI_gysi.csv",
    "drug_targets": 'data\\dadosPreProcessamento\\DadosIC- drug_targets.csv',
    "cancer": 'data\\dadosPreProcessamento\\DadosICcancer_filtrado.csv',
    "repo": "data\\dadosPreProcessamento\\repoDB.csv"
}
recall_ks = [10, 20, 50]


ppi, drug_targets, cancer, repoDB = load_data(paths)

Kernel = load_pickle('results\\2026-04-14_14-23-33\\kernel.pkl')
A_np  =load_pickle('results\\2026-04-14_14-23-33\\A.pkl')
B_np = load_pickle('results\\2026-04-14_14-23-33\\B.pkl')


P_d = build_association_dict(drug_targets, "drugbank_id", "entrez_id")
P_c = build_association_dict(cancer, "diseaseid", "geneid")

# Listas de nomes/drugs e cânceres para indexação
drug_names = list(P_d.keys())
cancer_names = list(P_c.keys())


k_seed = 10
seeds = [0, 1, 7, 13, 21, 42, 55, 77, 99, 100,
         123, 200, 256, 314, 420, 512, 777, 999, 1234, 2024]


verdade = build_ground_truth(repoDB, status_filter="approved")

resultados_seeds = {}

for seed in seeds:
    Wd, Wc, H, error_history, n_iter = nmf_two_matrices(
        A_np, B_np, k=k_seed,
        tol=1e-4, max_iter=10000,
        seed=seed
    )
    model = (Wd, Wc, H, error_history, n_iter)

    X        = efficacy_matrix(model)
    rankings = ranking_per_cancer(X, drug_names, cancer_names)

    auc_list = auc_per_cancer(X, drug_names, cancer_names, verdade)
    auc_med  = float(np.mean(auc_list)) if auc_list else 0.0

    recall_dict = {rk: recall_at_k(rankings, verdade, rk) for rk in recall_ks}

    resultados_seeds[seed] = {
        "auc_medio":  auc_med,
        "recall":     recall_dict,
        "iteracoes":  n_iter,
        "erro_final": error_history[-1],
        "model":      model,
    }

    print(
        f"seed={seed:5d} | "
        f"iter={n_iter:5d} | "
        f"custo_final={error_history[-1]:.6f} | "
        f"AUC={auc_med:.4f} | "
        + "  ".join(
            f"R@{rk}={np.mean(recall_dict[rk]):.4f}"
            for rk in recall_ks)
        )
# Após seu loop de seeds terminar
df = extrair_dados_para_dataframe(resultados_seeds)
stats = criar_tabela_estatisticas(df)
print(stats)
criar_boxplots_completo(df, savefig='resultados/boxplots_seeds.png')