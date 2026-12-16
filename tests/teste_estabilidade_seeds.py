"""
Teste de estabilidade do NMF com múltiplas seeds.

Para um k fixo, treina o NMF com várias seeds de inicialização e mede quanto
AUC, Recall@K, número de iterações e erro final variam entre elas.

Etapas:
    1. Carrega kernel, A e B de um experimento já salvo.
    2. Treina o NMF para cada seed e avalia (AUC média e Recall@K).
    3. Salva os resultados (.pkl).
    4. Resume a estabilidade (média, mediana, desvio, CV, amplitude...).
    5. Gera box plots, violin plots (opcional) e tabela resumida.
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # salva as figuras sem abrir janela; remova para exibir
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.loader import load_data
from evaluation.ground_truth import build_ground_truth
from evaluation.metrics import auc_per_cancer, recall_at_k
from evaluation.ranking import ranking_per_cancer
from features.matrices import build_association_dict
from models.nmf import nmf_two_matrices, efficacy_matrix
from utils.io import load_pickle, save_pickle

# -----------------------------------------------------------------------------
# Configurações
# -----------------------------------------------------------------------------
PATHS = {
    "ppi": os.path.join("data", "dadosPreProcessamento", "DadosIC- PPI_gysi.csv"),
    "drug_targets": os.path.join("data", "dadosPreProcessamento", "DadosIC- drug_targets.csv"),
    "cancer": os.path.join("data", "dadosPreProcessamento", "DadosICcancer_filtrado.csv"),
    "repo": os.path.join("data", "dadosPreProcessamento", "repoDB.csv"),
}

EXPERIMENT_PATH = os.path.join("results", "2026-04-14_14-23-33")  # A.pkl, B.pkl, kernel.pkl
RESULTS_DIR = os.path.join("results", "TesteEstabilidade")

K_SEED = 5
SEEDS = [0, 1, 7, 13, 21, 42, 55, 77, 99, 100,
         123, 200, 256, 314, 420, 512, 777, 999, 1234, 2024]
RECALL_KS = [10, 20, 50]

# True: treina tudo de novo. False: lê o .pkl já salvo em RESULTS_DIR.
RUN_SEEDS = True
MAKE_VIOLIN = False

RESULTS_PKL = os.path.join(RESULTS_DIR, f"resultados_seedsdim{K_SEED}.pkl")

METRICAS = ["AUC", "Recall@10", "Recall@20", "Recall@50", "Iterações", "Erro Final"]
CORES = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6", "#1abc9c"]


# =============================================================================
# 1. TREINO COM VÁRIAS SEEDS
# =============================================================================
def run_seed_test(A_np, B_np, drug_names, cancer_names, verdade):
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

        print(
            f"seed={seed:5d} | "
            f"iter={n_iter:5d} | "
            f"custo_final={error_history[-1]:.6f} | "
            f"AUC={auc_med:.4f} | "
            + "  ".join(f"R@{rk}={np.mean(recall_dict[rk]):.4f}" for rk in RECALL_KS)
        )

    return resultados_seeds


# =============================================================================
# 2. EXTRAÇÃO E RESUMO
# =============================================================================
def extrair_dados_de_seeds(resultados_seeds):
    """
    Converte resultados_seeds em DataFrame (1 linha por seed).

    recall_at_k devolve uma lista (um valor por câncer); nesse caso tira-se a média.
    Se já vier um float, usa direto.
    """
    dados = []
    for seed, resultado in resultados_seeds.items():
        linha = {"Seed": seed, "AUC": float(resultado["auc_medio"])}
        for rk in (10, 20, 50):
            valor = resultado["recall"][rk]
            if isinstance(valor, (list, tuple, np.ndarray)):
                valor = np.mean(valor)
            linha[f"Recall@{rk}"] = float(valor)
        linha["Iterações"] = float(resultado["iteracoes"])
        linha["Erro Final"] = float(resultado["erro_final"])
        dados.append(linha)

    return pd.DataFrame(dados).sort_values("Seed").reset_index(drop=True)


def analisar_estabilidade(resultados_seeds):
    """
    Tabela de estatísticas de estabilidade por métrica.
    Desvio padrão amostral (ddof=1); CV e amplitude relativa em % da média.
    """
    df = extrair_dados_de_seeds(resultados_seeds)

    resumo = []
    for metrica in METRICAS:
        valores = df[metrica].to_numpy(dtype=float)

        media = np.mean(valores)
        desvio = np.std(valores, ddof=1)
        minimo, maximo = np.min(valores), np.max(valores)
        amplitude = maximo - minimo

        resumo.append({
            "Métrica": metrica.replace("Erro Final", "Erro final"),
            "Média": media,
            "Mediana": np.median(valores),
            "Desvio Padrão": desvio,
            "Mín": minimo,
            "Máx": maximo,
            "CV": (desvio / abs(media)) * 100 if media != 0 else np.nan,
            "Amplitude": amplitude,
            "Amplitude Relativa (%)": (amplitude / abs(media)) * 100 if media != 0 else np.nan,
        })

    return pd.DataFrame(resumo)


# =============================================================================
# 3. GRÁFICOS E TABELA
# =============================================================================
def criar_boxplots_multiplos(resultados_seeds, savefig=None):
    """Uma figura com 6 box plots (2x3), pontos individuais e estatísticas."""
    print("📊 Gerando box plots...")
    df = extrair_dados_de_seeds(resultados_seeds)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Análise de Estabilidade do Modelo - Múltiplas Seeds (k={K_SEED})",
                 fontsize=20, fontweight="bold", y=0.995)
    axes = axes.flatten()

    for idx, metrica in enumerate(METRICAS):
        ax = axes[idx]
        valores = df[metrica].to_numpy(dtype=float)

        bp = ax.boxplot(
            valores, vert=True, patch_artist=True, widths=0.5, showmeans=True,
            meanprops=dict(marker="D", markerfacecolor="red",
                           markeredgecolor="darkred", markersize=10),
            medianprops=dict(color="black", linewidth=2),
            boxprops=dict(linewidth=1.5),
            whiskerprops=dict(linewidth=1.5, linestyle="--"),
            capprops=dict(linewidth=1.5),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(CORES[idx])
            patch.set_alpha(0.7)
            patch.set_linewidth(2)

        # Pontos individuais (jitter horizontal)
        x_scatter = np.random.normal(1, 0.05, size=len(valores))
        ax.scatter(x_scatter, valores, alpha=0.6, s=80, color="darkblue",
                   edgecolors="black", linewidth=0.8, zorder=3)

        ax.set_ylabel(metrica, fontsize=12, fontweight="bold")
        ax.set_xticks([])
        ax.grid(True, alpha=0.3, axis="y", linestyle="-", linewidth=0.5)
        ax.set_title(metrica, fontsize=14, fontweight="bold", pad=15)

        media = valores.mean()
        std = valores.std()
        cv = (std / abs(media) * 100) if media != 0 else 0
        stats_text = (
            f"Média: {media:.4f}\n"
            f"Mediana: {np.median(valores):.4f}\n"
            f"Desvio Padrão: {std:.4f}\n"
            f"CV: {cv:.1f}%\n"
            f"Min: {valores.min():.4f}\n"
            f"Max: {valores.max():.4f}"
        )
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes, fontsize=9,
                verticalalignment="top", horizontalalignment="right", family="monospace",
                bbox=dict(boxstyle="round,pad=0.8", facecolor=CORES[idx], alpha=0.2,
                          edgecolor=CORES[idx], linewidth=1.5))

    plt.tight_layout()
    if savefig:
        Path(savefig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(savefig, dpi=300, bbox_inches="tight")
        print(f"✓ Box plots salvos em: {savefig}\n")
    plt.close(fig)
    return df


def criar_violin_plots(resultados_seeds, savefig=None):
    """Violin plots (mostram a forma da distribuição)."""
    print("📊 Gerando violin plots...")
    df = extrair_dados_de_seeds(resultados_seeds)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Análise de Estabilidade - Violin Plots",
                 fontsize=20, fontweight="bold", y=0.995)
    axes = axes.flatten()

    for idx, metrica in enumerate(METRICAS):
        ax = axes[idx]
        valores = df[metrica].to_numpy(dtype=float)

        parts = ax.violinplot(valores, vert=True, showmeans=True, showmedians=True)
        for pc in parts["bodies"]:
            pc.set_facecolor(CORES[idx])
            pc.set_alpha(0.7)

        ax.set_ylabel(metrica, fontsize=12, fontweight="bold")
        ax.set_xticks([])
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_title(metrica, fontsize=14, fontweight="bold")

    plt.tight_layout()
    if savefig:
        Path(savefig).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(savefig, dpi=300, bbox_inches="tight")
        print(f"✓ Violin plots salvos em: {savefig}\n")
    plt.close(fig)


def criar_tabela_resumida(df, savefig=None):
    """Tabela de estatísticas (desvio populacional, ddof=0). Salva .csv e .html."""
    print("📋 Gerando tabela resumida...")

    stats = []
    for metrica in METRICAS:
        valores = df[metrica].to_numpy(dtype=float)
        media = valores.mean()
        std = valores.std()
        cv = (std / abs(media) * 100) if media != 0 else 0
        stats.append({
            "Métrica": metrica,
            "Média": f"{media:.6f}",
            "Mediana": f"{np.median(valores):.6f}",
            "Desvio Padrão": f"{std:.6f}",
            "CV (%)": f"{cv:.2f}",
            "Mín": f"{valores.min():.6f}",
            "Máx": f"{valores.max():.6f}",
        })

    df_stats = pd.DataFrame(stats)
    print("\n" + "=" * 100)
    print(df_stats.to_string(index=False))
    print("=" * 100 + "\n")

    if savefig:
        Path(savefig).parent.mkdir(parents=True, exist_ok=True)
        csv_path = savefig.replace(".html", ".csv")
        df_stats.to_csv(csv_path, index=False)
        print(f"✓ Tabela CSV salva em: {csv_path}")

        html = df_stats.to_html(index=False, border=0)
        html_content = f"""
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Análise de Estabilidade</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
                h1 {{ color: #333; text-align: center; }}
                table {{
                    border-collapse: collapse; width: 100%; max-width: 1000px;
                    margin: 20px auto; background-color: white;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }}
                th, td {{ border: 1px solid #ddd; padding: 12px; text-align: center; }}
                th {{ background-color: #3498db; color: white; font-weight: bold; font-size: 14px; }}
                tr:nth-child(even) {{ background-color: #f9f9f9; }}
                tr:hover {{ background-color: #f0f0f0; }}
            </style>
        </head>
        <body>
            <h1>Análise de Estabilidade do Modelo</h1>
            {html}
        </body>
        </html>
        """
        with open(savefig, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"✓ Tabela HTML salva em: {savefig}\n")

    return df_stats


# =============================================================================
# MAIN
# =============================================================================
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if RUN_SEEDS:
        # Dados e matrizes do experimento salvo
        ppi, drug_targets, cancer, repo_db = load_data(PATHS)

        A_np = load_pickle(os.path.join(EXPERIMENT_PATH, "A.pkl"))
        B_np = load_pickle(os.path.join(EXPERIMENT_PATH, "B.pkl"))

        P_d = build_association_dict(drug_targets, "drugbank_id", "entrez_id")
        P_c = build_association_dict(cancer, "diseaseid", "geneid")
        drug_names = list(P_d.keys())
        cancer_names = list(P_c.keys())

        verdade = build_ground_truth(repo_db, status_filter="approved")

        resultados_seeds = run_seed_test(A_np, B_np, drug_names, cancer_names, verdade)
        save_pickle(resultados_seeds, RESULTS_PKL)
    else:
        print(f"📂 Carregando: {RESULTS_PKL}")
        resultados_seeds = load_pickle(RESULTS_PKL)
        print(f"✓ {len(resultados_seeds)} seeds carregadas\n")

    # Resumo de estabilidade
    resumo = analisar_estabilidade(resultados_seeds)
    print(resumo.to_string(index=False))
    save_pickle(resumo, os.path.join(RESULTS_DIR, "resumo_estabilidade.pkl"))

    # Gráficos e tabela
    df = criar_boxplots_multiplos(
        resultados_seeds,
        savefig=os.path.join(RESULTS_DIR, f"boxplots_seeds_k{K_SEED}.png"),
    )
    if MAKE_VIOLIN:
        criar_violin_plots(
            resultados_seeds,
            savefig=os.path.join(RESULTS_DIR, f"violin_seeds_k{K_SEED}.png"),
        )
    criar_tabela_resumida(
        df, savefig=os.path.join(RESULTS_DIR, f"tabela_estabilidade_k{K_SEED}.html")
    )


if __name__ == "__main__":
    main()
