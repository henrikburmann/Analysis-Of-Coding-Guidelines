import os
import pandas as pd
import numpy as np
import networkx as nx
from community import community_louvain

# ----------------------------
# File for clustering. Cases for where tags are not filtered out from step 2 is also produced, however never used in the thesis
# ----------------------------


# P1 descriptor matrices (binary)
P1_TAGS_ALL_GUIDELINES_FILE = "../2. Data structuring and Feature Extraction/Output/Phase 1/Extracted_Tags_All_Guidelines.csv"
P1_TAGS_ONLY_RULES_FILE     = "../2. Data structuring and Feature Extraction/Output/Phase 1/Extracted_Tags_Only_Rules.csv"

P1_CLUSTER_DIR = "Output/Clusters/Phase 1"
os.makedirs(P1_CLUSTER_DIR, exist_ok=True)

# P2 descriptor matrices (binary)
P2_TAGS_ALL_GUIDELINES_FILE = "../2. Data structuring and Feature Extraction/Output/Phase 2/Extracted_Tags_All_Guidelines.csv"
P2_TAGS_ONLY_RULES_FILE     = "../2. Data structuring and Feature Extraction/Output/Phase 2/Extracted_Tags_Only_Rules.csv"

P2_CLUSTER_DIR = "Output/Clusters/Phase 2"
os.makedirs(P2_CLUSTER_DIR, exist_ok=True)

# Global Jaccard threshold
MIN_JACCARD = 0.01


def cluster_descriptors(input_file: str, min_occ: int, is_rules: bool, kind: str):

    if kind not in {"P1", "P2"}:
        raise ValueError("kind must be 'P1' or 'P2'")

    scope = "Only_Rules" if is_rules else "All_Guidelines"
    freq_name = "Min2" if min_occ >= 2 else "All"

    # Choose output directory and descriptor label name based on kind
    if kind == "P1":
        cluster_dir = P1_CLUSTER_DIR
        label_col = "Phase 1"
    else:
        cluster_dir = P2_CLUSTER_DIR
        label_col = "Phase 2"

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
    # Creates a symmetrical similarity matrix
    jaccard_matrix = np.divide(
        co_matrix,
        union_matrix,
        out=np.zeros_like(co_matrix, float),
        where=union_matrix != 0
    )

    jaccard_df = pd.DataFrame(
    jaccard_matrix,
    index=descriptor_names,
    columns=descriptor_names
    )

    jaccard_df.to_csv(output_path)
    print(jaccard_df)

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
    # PHASE 1
    # ----------------------------
    # All guidelines — with and without Min2
    cluster_descriptors(P1_TAGS_ALL_GUIDELINES_FILE, min_occ=1, is_rules=False, kind="P1")
    cluster_descriptors(P1_TAGS_ALL_GUIDELINES_FILE, min_occ=2, is_rules=False, kind="P1")

    # Only rules — with and without Min2
    cluster_descriptors(P1_TAGS_ONLY_RULES_FILE, min_occ=1, is_rules=True, kind="P1")
    cluster_descriptors(P1_TAGS_ONLY_RULES_FILE, min_occ=2, is_rules=True, kind="P1")

    # ----------------------------
    # PHASE 2
    # ----------------------------
    # All guidelines — with and without Min2
    cluster_descriptors(P2_TAGS_ALL_GUIDELINES_FILE, min_occ=1, is_rules=False, kind="P2")
    cluster_descriptors(P2_TAGS_ALL_GUIDELINES_FILE, min_occ=2, is_rules=False, kind="P2")

    # Only rules — with and without Min2
    cluster_descriptors(P2_TAGS_ONLY_RULES_FILE, min_occ=1, is_rules=True, kind="P2")
    cluster_descriptors(P2_TAGS_ONLY_RULES_FILE, min_occ=2, is_rules=True, kind="P2")

    print("\n📌 Descriptor clustering complete.")
