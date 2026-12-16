"""
Implementação da abordagem hibrida de medicina de rede usando kernel  e filtragem
colaborativa usando NMF (Non-negative Matrix Factorization).

Teste do modelo Hibrido (fatoração conjunta das matrizes A: drogas e B: cânceres).

Etapas:
    1. Experimento principal: treina modelos para vários k, avalia (AUC e recall@K),
       salva o experimento e gera os gráficos.
    2. Teste de estabilidade: repete o treino com várias seeds (k fixo) e
       resume a variabilidade da AUC.
"""
import numpy as np

from data.loader import load_data
from evaluation.ground_truth import build_ground_truth
from evaluation.metrics import *
from evaluation.ranking import *
from features.matrices import *
from graph.diffusion import build_graph, compute_diffusion_matrix
from models.nmf import test_multiple_k, nmf_two_matrices
from utils.io import *
from utils.logger import setup_logger
from utils.model_io import save_model
from visualization.plots import *

# -----------------------------------------------------------------------------
# Configurações
# -----------------------------------------------------------------------------
PATHS = {
    "ppi": "data\\dadosPreProcessamento\\DadosIC- PPI_gysi.csv",
    "drug_targets": "data\\dadosPreProcessamento\\DadosIC- drug_targets.csv",
    "cancer": "data\\dadosPreProcessamento\\DadosICcancer_filtrado.csv",
    "repo": "data\\dadosPreProcessamento\\repoDB.csv",
}

K_VALUES = [5, 10, 15, 20]
RECALL_KS = [10, 20, 50]

# Teste de estabilidade
K_SEED = 10
SEEDS = [0, 1, 7, 13, 21, 42, 55, 77, 99, 100,
         123, 200, 256, 314, 420, 512, 777, 999, 1234, 2024]


def run_experiment():
    """Experimento principal. Retorna tudo o que o teste de seeds reaproveita."""
    ppi, drug_targets, cancer, repo_db = load_data(PATHS)

    # 1. Setup
    exp_path = create_experiment_folder()
    logger = setup_logger(exp_path)
    logger.info("Iniciando experimento")

    # 2. Grafo + difusão
    G = build_graph(ppi)
    kernel, nodes, node_index = compute_diffusion_matrix(G)

    # 3. Matrizes A (drogas) e B (cânceres)
    P_d = build_association_dict(drug_targets, "drugbank_id", "entrez_id")
    P_c = build_association_dict(cancer, "diseaseid", "geneid")

    A = build_matrix(P_d, nodes, kernel, node_index)
    B = build_matrix(P_c, nodes, kernel, node_index)

    A_bin = binarize(A)
    B_bin = binarize(B)

    drug_names = A_bin.index.tolist()
    cancer_names = B_bin.index.tolist()

    A_np = A_bin.to_numpy()
    B_np = B_bin.to_numpy()

    # 4. Modelos para cada k
    modelos = test_multiple_k(A_np, B_np, K_VALUES, tol=1e-4, max_iter=1000)

    # 5. Ground truth (RepoDB)
    verdade = build_ground_truth(repo_db)
    verdade = filter_truth_by_available_nodes(verdade, drug_names, cancer_names)
    logger.info(f"Total pares verdade: {len(verdade)}")

    # 6. Loop de avaliação
    resultados = {}
    for k, model in modelos.items():
        logger.info(f"Avaliando modelo k={k}")

        X = efficacy_matrix(model)
        rankings = ranking_per_cancer(X, drug_names, cancer_names)

        auc_por_cancer = auc_per_cancer(X, drug_names, cancer_names, verdade)
        auc_medio = np.mean(auc_por_cancer) if auc_por_cancer else 0.0

        recall_dict = {}
        for rk in RECALL_KS:
            recall_dict[rk] = recall_at_k(rankings, verdade, rk)

        save_model(model, exp_path, f"k_{k}")

        resultados[k] = {
            "auc_medio": auc_medio,
            "auc_por_cancer": auc_por_cancer,
            "recall": recall_dict,
        }

    # 7. Salvar experimento
    save_experiment(exp_path, kernel, A_np, B_np, modelos, resultados)
    logger.info("Experimento finalizado")

    return exp_path, kernel, A_np, B_np, modelos, resultados, verdade, drug_names, cancer_names


def make_plots(exp_path):
    """Recarrega o experimento salvo e gera os gráficos."""
    exp = load_experiment(exp_path)
    modelos = exp["modelos"]
    resultados = exp["resultados"]

    resultados_auc = {k: v["auc_por_cancer"] for k, v in resultados.items()}
    resultados_recall = {k: v["recall"] for k, v in resultados.items()}
    k_disponiveis = list(next(iter(resultados.values()))["recall"].keys())

    plot_auc_boxplot(resultados_auc, save_path=f"{exp_path}/plots")
    plot_recall_boxplots(resultados_recall, save_path=f"{exp_path}/plots", k_list=k_disponiveis)
    plot_convergence(modelos, save_path=f"{exp_path}/plots")


def seed_stability_test(A_np, B_np, verdade, drug_names, cancer_names):
    """Treina o NMF com várias seeds e mede a variabilidade da AUC média."""
    resultados_seeds = {}

    for seed in SEEDS:
        Wd, Wc, H, error_history, n_iter = nmf_two_matrices(
            A_np, B_np, k=K_SEED,
            tol=1e-4, max_iter=10000,
            seed=seed,
        )
        model = (Wd, Wc, H, error_history, n_iter)

        X = efficacy_matrix(model)
        rankings = ranking_per_cancer(X, drug_names, cancer_names)

        auc_list = auc_per_cancer(X, drug_names, cancer_names, verdade)
        auc_med = float(np.mean(auc_list)) if auc_list else 0.0

        recall_dict = {rk: recall_at_k(rankings, verdade, rk) for rk in RECALL_KS}

        resultados_seeds[seed] = {
            "auc_medio": auc_med,
            "recall": recall_dict,
            "iteracoes": n_iter,
            "erro_final": error_history[-1],
            "model": model,
        }

        print(f"seed={seed:5d} | iter={n_iter:5d} | AUC={auc_med:.4f} | "
              + "  ".join(f"R@{rk}={np.mean(recall_dict[rk]):.4f}" for rk in RECALL_KS))

    auc_values = [resultados_seeds[s]["auc_medio"] for s in resultados_seeds]

    print("\n=== Estabilidade da AUC entre seeds ===")
    print("Média:", np.mean(auc_values))
    print("STD AUC:", np.std(auc_values))
    print("CV AUC:", np.std(auc_values) / np.mean(auc_values))
    print("Range AUC:", np.max(auc_values) - np.min(auc_values))

    return resultados_seeds


def main():
    (exp_path, kernel, A_np, B_np, modelos, resultados,
     verdade, drug_names, cancer_names) = run_experiment()

    make_plots(exp_path)
    seed_stability_test(A_np, B_np, verdade, drug_names, cancer_names)


if __name__ == "__main__":
    main()
