import pandas as pd

def load_data(paths):
    ppi = pd.read_csv(paths["ppi"])
    drug_targets = pd.read_csv(paths["drug_targets"])
    cancer = pd.read_csv(paths["cancer"])
    repo = pd.read_csv(paths["repo"])

    return ppi, drug_targets, cancer, repo


def load_kegg_pathways(file_path: str) -> dict:
    """
    Lê o arquivo GMT do KEGG mapeando a via para uma lista de Entrez IDs (int).
    """
    pathway_dict = {}
    
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            pathway_name = parts[0]   # Primeira coluna: Nome da via (Ex: KEGG_APOPTOSIS)
            # parts[1] é o link/descrição do MSigDB 
            gene_ids = [int(g) for g in parts[2:] if g.isdigit()] # Demais colunas são os IDs numéricos
            
            pathway_dict[pathway_name] = gene_ids
            
    return pathway_dict

# Uso:
# kegg_data = load_kegg_pathways("c2.cp.kegg_legacy.v2026.1.Hs.entrez.gmt")