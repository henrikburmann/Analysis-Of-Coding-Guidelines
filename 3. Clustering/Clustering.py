import os
import pandas as pd
import numpy as np
import networkx as nx
from community import community_louvain

# ----------------------------
# CONFIG
# ----------------------------

# Tag descriptor matrices (binary)
TAGS_ALL_GUIDELINES_FILE = "../2. File Manipulation/Output/Tags/Extracted_Tags_All_Guidelines.csv"
TAGS_ONLY_RULES_FILE     = "../2. File Manipulation/Output/Tags/Extracted_Tags_Only_Rules.csv"

TAGS_CLUSTER_DIR = "Output/Clusters/Tags"
os.makedirs(TAGS_CLUSTER_DIR, exist_ok=True)

# Keyword descriptor matrices (binary)
KEYWORDS_ALL_GUIDELINES_FILE = "../2. File Manipulation/Output/Keywords/Extracted_Keywords_All_Guidelines.csv"
KEYWORDS_ONLY_RULES_FILE     = "../2. File Manipulation/Output/Keywords/Extracted_Keywords_Only_Rules.csv"

KEYWORDS_CLUSTER_DIR = "Output/Clusters/Keywords"
os.makedirs(KEYWORDS_CLUSTER_DIR, exist_ok=True)

# Global Jaccard threshold
MIN_JACCARD = 0.05


def cluster_descriptors(input_file: str, min_occ: int, is_rules: bool, kind: str):
    """
    Build Jaccard + Louvain clusters for binary descriptor matrices.

    Parameters
    ----------
    input_file : str
        Path to the CSV with binary descriptors (first col = rule code, rest = descriptors).
    min_occ : int
        Minimum number of rules a descriptor must appear in to be included (e.g., 1 or 2).
    is_rules : bool
        True for "Only_Rules", False for "All_Guidelines".
    kind : str
        "Tags" or "Keywords" (affects output directory and label column name).
    """

    if kind not in {"Tags", "Keywords"}:
        raise ValueError("kind must be 'Tags' or 'Keywords'")

    scope = "Only_Rules" if is_rules else "All_Guidelines"
    freq_name = "Min2" if min_occ >= 2 else "All"

    # Choose output directory and descriptor label name based on kind
    if kind == "Tags":
        cluster_dir = TAGS_CLUSTER_DIR
        label_col = "Tag"
    else:
        cluster_dir = KEYWORDS_CLUSTER_DIR
        label_col = "Keyword"

    output_filename = f"Clusters_{kind}_{scope}_{freq_name}.csv"
    output_path = os.path.join(cluster_dir, output_filename)

    print(f"\n🔹 Processing {kind}: {output_filename}")
    print(f"   Input = {input_file}")
    print(f"   min_occ = {min_occ}, MIN_JACCARD = {MIN_JACCARD}")

    # Load binary descriptor matrix
    df = pd.read_csv(input_file, sep=None, engine="python")

    # All columns except the first (rule code) are descriptor columns
    descriptor_cols = df.columns[1:]
    if len(descriptor_cols) == 0:
        print("⚠️ No descriptor columns found. Skipping.")
        return

    # Descriptor × Rule matrix (rows = descriptors, cols = rules)
    # df[descriptor_cols] has shape (n_rules, n_descriptors)
    # Transpose → (n_descriptors, n_rules)
    X_full = df[descriptor_cols].T.to_numpy(dtype=int)
    descriptor_names_full = np.array(descriptor_cols)
    descriptor_freq_full = X_full.sum(axis=1)  # occurrences per descriptor

    # Filter by minimum occurrence
    mask = descriptor_freq_full >= min_occ
    X = X_full[mask]
    descriptor_names = descriptor_names_full[mask]
    descriptor_freq = descriptor_freq_full[mask]

    if len(descriptor_names) == 0:
        print("⚠️ No descriptors meet minimum occurrence threshold. Skipping.")
        return

    # ----------------------------
    # Build graph with Jaccard weights
    # ----------------------------
    G = nx.Graph()
    G.add_nodes_from(descriptor_names)

    # Co-occurrence matrix: how many rules each pair co-occurs in
    co_matrix = np.dot(X, X.T)
    np.fill_diagonal(co_matrix, 0)

    # Union sizes for each pair
    union_matrix = descriptor_freq[:, None] + descriptor_freq[None, :] - co_matrix

    # Jaccard similarity
    jaccard_matrix = np.divide(
        co_matrix,
        union_matrix,
        out=np.zeros_like(co_matrix, float),
        where=union_matrix != 0
    )

    # Add edges where Jaccard >= threshold
    edges = []
    n = len(descriptor_names)
    for i in range(n):
        for j in range(i + 1, n):
            w = jaccard_matrix[i, j]
            if w >= MIN_JACCARD:
                edges.append((descriptor_names[i], descriptor_names[j], float(w)))

    G.add_weighted_edges_from(edges)

    if G.number_of_nodes() == 0:
        print("⚠️ Graph has no nodes. Skipping.")
        return

    # ----------------------------
    # Louvain community detection
    # ----------------------------
    partition = community_louvain.best_partition(G, random_state=42)
    df_clusters = (
        pd.DataFrame(partition.items(), columns=[label_col, "Cluster"])
        .sort_values("Cluster")
        .reset_index(drop=True)
    )

    # Save clusters
    df_clusters.to_csv(output_path, index=False)
    print(f"✅ Saved {kind} clusters → {output_path}")


if __name__ == "__main__":
    # ----------------------------
    # TAGS
    # ----------------------------
    # All guidelines — with and without Min2
    cluster_descriptors(TAGS_ALL_GUIDELINES_FILE, min_occ=1, is_rules=False, kind="Tags")
    cluster_descriptors(TAGS_ALL_GUIDELINES_FILE, min_occ=2, is_rules=False, kind="Tags")

    # Only rules — with and without Min2
    cluster_descriptors(TAGS_ONLY_RULES_FILE, min_occ=1, is_rules=True, kind="Tags")
    cluster_descriptors(TAGS_ONLY_RULES_FILE, min_occ=2, is_rules=True, kind="Tags")

    # ----------------------------
    # KEYWORDS
    # ----------------------------
    # All guidelines — with and without Min2
    cluster_descriptors(KEYWORDS_ALL_GUIDELINES_FILE, min_occ=1, is_rules=False, kind="Keywords")
    cluster_descriptors(KEYWORDS_ALL_GUIDELINES_FILE, min_occ=2, is_rules=False, kind="Keywords")

    # Only rules — with and without Min2
    cluster_descriptors(KEYWORDS_ONLY_RULES_FILE, min_occ=1, is_rules=True, kind="Keywords")
    cluster_descriptors(KEYWORDS_ONLY_RULES_FILE, min_occ=2, is_rules=True, kind="Keywords")

    print("\n📌 Descriptor clustering (Tags + Keywords) complete.")
