# Medicina de rede e filtragem colaborativa no reposicionamento de medicamentos em oncologia

Código do projeto de **Iniciação Científica** desenvolvido na Universidade Federal do ABC (UFABC), Edital 1/2025.

- **Autor:** Kleber Lucas Santana Santos
- **Orientadora:** Suzana de Siqueira Santos
- **Financiamento:** Bolsa FAPESP, processo nº 2025/15216-6
- **Área:** Computação e Bioinformática
- **Palavras-chave:** reposicionamento de drogas, câncer, descoberta de fármacos, filtragem colaborativa, NMF, medicina de rede, interações proteína-proteína

## Resumo

O reposicionamento de fármacos busca novas indicações para medicamentos já aprovados, o que reduz o custo e o tempo de desenvolvimento em relação à descoberta tradicional. Este projeto adapta ao câncer a abordagem híbrida de Santos et al. (2025), proposta originalmente para antivirais, que combina **medicina de rede** e **filtragem colaborativa com Fatoração de Matrizes Não Negativas (NMF)**.

Os genes associados a cada tipo de câncer representam perturbações na rede de interações proteína-proteína (PPI), e os alvos moleculares dos fármacos modelam o efeito dos compostos sobre essa mesma rede. As duas informações são integradas em um espaço latente comum, em que fármacos e cânceres são vetores comparáveis, e a similaridade entre eles serve de escore de reposicionamento. O modelo foi implementado em Python, como complemento à implementação original em R.

## Método

```mermaid
flowchart LR
    A[Rede PPI] --> B[Kernel de difusão]
    C[Alvos dos fármacos: DrugBank] --> D[Matriz A: fármacos x proteínas]
    E[Genes dos cânceres: DisGeNET] --> F[Matriz B: cânceres x proteínas]
    B --> D
    B --> F
    D --> G[NMF conjunta com H compartilhada]
    F --> G
    G --> H[Predição: X = Wd Wc^T]
    H --> I[Ranking de fármacos por câncer]
    I --> J[Avaliação com o RepoDB: AUC e Recall@K]
    G --> K[Plausibilidade biológica: vias do KEGG]
```

### 1. Matrizes de perturbação

A rede PPI é um grafo não direcionado e sem pesos. Com $A_G$ a matriz de adjacência, $D$ a matriz de graus e $\tilde{L} = I - D^{-1/2} A_G D^{-1/2}$ o Laplaciano normalizado, usa-se um kernel de passeio aleatório de $p$ passos:

$$K = (aI - \tilde{L})^p, \quad a \ge 2, \quad p = 2$$

A perturbação de um conjunto $P$ de proteínas-semente (alvos de um fármaco ou genes de um câncer) sobre a proteína $i$ é o valor máximo do kernel entre $i$ e qualquer proteína de $P$:

$$\text{perturbação}(P, i) = \max_{j \in P} K_{ij}$$

Isso gera a matriz **A** (fármacos × proteínas) e a matriz **B** (cânceres × proteínas), ambas binarizadas para reter apenas as 10% maiores perturbações.

### 2. NMF conjunta

As duas matrizes são decompostas ao mesmo tempo, compartilhando a matriz latente de proteínas $H$:

$$A \approx W_d H, \qquad B \approx W_c H$$

$$\min f(W_d, W_c, H) = \lVert A - W_d H \rVert_F^2 + \lVert B - W_c H \rVert_F^2$$

Não havia regras de atualização prontas para a decomposição simultânea, então elas foram deduzidas a partir de Lee e Seung (2000), derivando a função objetivo e separando as partes positivas e negativas:

$$W_d \leftarrow W_d \circ \frac{A H^\top}{W_d H H^\top + 10^{-9}}, \qquad W_c \leftarrow W_c \circ \frac{B H^\top}{W_c H H^\top + 10^{-9}}$$

$$H \leftarrow H \circ \frac{W_d^\top A + W_c^\top B}{W_d^\top W_d H + W_c^\top W_c H + 10^{-9}}$$

A dimensão latente adotada foi **k = 10**, e o critério de parada foi a diferença relativa do custo abaixo de $10^{-4}$, com no máximo 1000 iterações.

### 3. Predição e ranking

A predição é $\hat{X} = W_d W_c^\top$. O valor $\hat{X}_{ij}$ é alto quando o fármaco $i$ e o câncer $j$ ocupam regiões próximas do espaço latente. Para cada câncer, os fármacos são ordenados pelo escore predito.

### 4. Avaliação

- **Validação:** associações com rótulo "Approved" do RepoDB, por tipo de câncer, com AUC-ROC e Recall@K (K = 10, 20 e 50).
- **Estabilidade:** 20 execuções com sementes diferentes.
- **Comparação:** o modelo proposto contra (i) um modelo só com kernel, sem fatoração, e (ii) o método de Guney et al. (2016).
- **Plausibilidade biológica:** similaridade de cosseno entre os vetores latentes de proteínas que compartilham ou não vias do KEGG.

## Dados

| Fonte | Uso |
|---|---|
| DrugBank | Alvos moleculares dos fármacos aprovados |
| DisGeNET | Associações gene-doença, filtradas para o escopo oncológico |
| Rede PPI humana de Morselli Gysi et al. (2021) | Base da difusão |
| RepoDB | Validação (somente associações "Approved", 6.677 no total) |
| KEGG | 186 vias metabólicas, usadas na análise de plausibilidade biológica |

Como o DisGeNET cobre todas as categorias de doenças, foi criada uma lista de termos associados a câncer (carcinoma, sarcoma, lymphoma, leukemia, melanoma, glioma, neoplasm, tumor, entre outros), e só ficaram as doenças cujo nome ou descrição continha ao menos um deles.

**Conjunto final:** 793 fármacos, 157 tipos de câncer e uma rede PPI com 18.505 proteínas e mais de 327.000 interações.

**Licenças e redistribuição.** <!-- PREENCHER: o DrugBank e o DisGeNET têm termos de uso próprios. Indique quais arquivos de dados não estão no repositório e onde obtê-los. -->

## Resultados

### Convergência

Em todos os valores testados de k, o erro de reconstrução cai bastante nas primeiras iterações e depois converge de forma lenta e monótona. Quanto maior o k, menor o erro final e maior o número de iterações até a convergência.

| k | Iterações até a convergência |
|---|---|
| 5 | 94 |
| 10 | 130 |
| 15 | 141 |
| 20 | 176 |

### Estabilidade em relação à inicialização

Estatísticas de 20 execuções com sementes diferentes (0, 1, 7, 13, 21, 42, 55, 77, 99, 100, 123, 200, 256, 314, 420, 512, 777, 999, 1234 e 2024), com k = 10.

| Métrica | Média | Mediana | Desvio padrão | Mín | Máx | CV (%) |
|---|---|---|---|---|---|---|
| AUC | 0,7522 | 0,7522 | 0,0119 | 0,7255 | 0,7741 | 1,58 |
| Recall@10 | 0,0818 | 0,0000 | 0,1840 | 0,0000 | 1,0000 | 224,78 |
| Recall@20 | 0,1184 | 0,0000 | 0,2179 | 0,0000 | 1,0000 | 184,00 |
| Recall@50 | 0,2444 | 0,0000 | 0,3135 | 0,0000 | 1,0000 | 128,24 |
| Iterações | 136,10 | 131,00 | 24,26 | 105,00 | 202,00 | 17,83 |
| Erro final | 697.576,81 | 697.589,84 | 2.701,02 | 693.316,94 | 701.713,55 | 0,39 |

A AUC e o erro final são muito estáveis. O Recall@K varia bastante porque é calculado por tipo de câncer e vale zero sempre que nenhuma das K primeiras predições coincide com uma associação do RepoDB. O desempenho é, portanto, heterogêneo entre os cânceres, e os que têm poucas associações de referência tendem a ficar com recall nulo.

### Comparação com modelos de referência

| Modelo | Mediana da AUC-ROC por câncer |
|---|---|
| **Modelo proposto (NMF conjunta, k = 10)** | **0,749** |
| Apenas kernel de difusão | 0,713 |
| Guney et al. (2016) | 0,597 |

O modelo proposto também teve a distribuição mais concentrada. Em Recall@10 e Recall@20, ficou claramente acima dos outros dois, e em Recall@50 manteve a maior média (0,244), embora a diferença seja menor.

### Plausibilidade biológica

Pares de proteínas que compartilham ao menos uma via do KEGG têm similaridade de cosseno maior nos vetores latentes do que pares sem via em comum. A diferença foi avaliada sobre 612.750 pares em cada grupo, com p < 10⁻¹⁰.

| Grupo | Média | Mediana |
|---|---|---|
| Compartilham via | 0,566 | 0,580 |
| Não compartilham | 0,498 | 0,489 |

## Limitações e trabalhos futuros

- O desempenho varia entre os tipos de câncer, em grande parte pelo desequilíbrio no número de associações de referência no RepoDB. Uma análise estratificada por esse número fica como trabalho futuro.
- O método depende da qualidade e da cobertura da rede PPI.
- Há sensibilidade a hiperparâmetros como a dimensão latente (k) e o número de passos do kernel (p).
- A binarização descarta informação quantitativa das perturbações.
- Próximos passos: regularização com matrizes de similaridade entre fármacos e entre doenças, formas alternativas de calcular a perturbação na rede, uso de dados transcriptômicos e a análise estratificada citada acima.

## Estrutura do repositório

<!-- AJUSTAR: confira os nomes reais das pastas e dos arquivos no repositório -->

```text
.
├── pipeline/            # código do modelo
├── data/                # dados de entrada processados
├── results/             # métricas, tabelas e figuras
├── requirements.txt
└── README.md
```

## Como reproduzir

Pré-requisito: Python 3 <!-- PREENCHER: versão -->.

```bash
git clone https://github.com/KleberNullPointer/CancerDrugRepo-IC.git
cd CancerDrugRepo-IC
python -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python pipeline/pipeline.py        # AJUSTAR: comando e argumentos reais
```

<!-- AJUSTAR: descreva como obter os dados, fixar a semente, escolher o k e onde os resultados são gravados -->

## Uso de inteligência artificial

O projeto contou com o auxílio de ferramentas de IA (Claude, Gemini e ChatGPT) no esclarecimento de dúvidas de sintaxe, em estratégias de organização e otimização do código e em consultas sobre formatação em LaTeX. Todo o material produzido foi revisado, verificando-se a correção dos algoritmos e a coerência com a lógica do projeto.

## Referências

- DE SIQUEIRA SANTOS, S.; YANG, H.; GALEANO, A.; PACCANARO, A. Host centric drug repurposing for viral diseases. *PLOS Computational Biology*, v. 21, n. 4, e1012876, 2025.
- BARABÁSI, A.-L.; GULBAHCE, N.; LOSCALZO, J. Network medicine: a network-based approach to human disease. *Nature Reviews Genetics*, v. 12, n. 1, p. 56-68, 2011.
- KONDOR, R.; VERT, J.-P. Diffusion kernels. In: *Kernel Methods in Computational Biology*. MIT Press, 2004. p. 171-192.
- SMOLA, A. J.; KONDOR, R. Kernels and regularization on graphs. In: *Learning Theory and Kernel Machines*. Springer, 2003. p. 144-158.
- LEE, D. D.; SEUNG, H. S. Learning the parts of objects by non-negative matrix factorization. *Nature*, v. 401, p. 788-791, 1999.
- LEE, D. D.; SEUNG, H. S. Algorithms for non-negative matrix factorization. *Advances in Neural Information Processing Systems*, v. 13, p. 556-562, 2000.
- BERRY, M. W. et al. Algorithms and applications for approximate nonnegative matrix factorization. *Computational Statistics & Data Analysis*, v. 52, n. 1, p. 155-173, 2007.
- GUNEY, E.; MENCHE, J.; VIDAL, M.; BARABÁSI, A.-L. Network-based in silico drug efficacy screening. *Nature Communications*, v. 7, 10331, 2016.
- MORSELLI GYSI, D. et al. Network medicine framework for identifying drug-repurposing opportunities for COVID-19. *PNAS*, v. 118, n. 19, e2025581118, 2021.
- KNOX, C. et al. DrugBank 6.0: the DrugBank Knowledgebase for 2024. *Nucleic Acids Research*, v. 52, n. D1, p. D1265-D1275, 2024.
- PIÑERO, J. et al. The DisGeNET knowledge platform for disease genomics: 2019 update. *Nucleic Acids Research*, v. 48, n. D1, p. D845-D855, 2020.
- BROWN, A. S.; PATEL, C. J. A standard database for drug repositioning. *Scientific Data*, v. 4, 170029, 2017.
- KANEHISA, M.; GOTO, S. KEGG: Kyoto Encyclopedia of Genes and Genomes. *Nucleic Acids Research*, v. 28, n. 1, p. 27-30, 2000.

## Agradecimentos

Projeto realizado com apoio da Fundação de Amparo à Pesquisa do Estado de São Paulo (FAPESP), processo nº 2025/15216-6. As opiniões, hipóteses e conclusões ou recomendações expressas neste material são de responsabilidade dos autores e não necessariamente refletem a visão da FAPESP.
