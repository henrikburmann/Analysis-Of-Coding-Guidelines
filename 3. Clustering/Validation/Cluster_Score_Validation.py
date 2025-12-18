import os
import numpy as np
import pandas as pd
import networkx as nx

from community import community_louvain  # python-louvain
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.stats import chi2_contingency  # not strictly needed, but fine to have


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

# Descriptor matrices (binary, first column = Rule code)
TAGS_ONLY_RULES_FILE      = "../../2. File Manipulation/Output/Tags/Extracted_Tags_Only_Rules.csv"
TAGS_ALL_GUIDELINES_FILE  = "../../2. File Manipulation/Output/Tags/Extracted_Tags_All_Guidelines.csv"

KEYWORDS_ONLY_RULES_FILE     = "../../2. File Manipulation/Output/Keywords/Extracted_Keywords_Only_Rules.csv"
KEYWORDS_ALL_GUIDELINES_FILE = "../../2. File Manipulation/Output/Keywords/Extracted_Keywords_All_Guidelines.csv"

# Cluster files (produced by your clustering script)
TAGS_CLUSTER_DIR     = "../Output/Clusters/Tags"
KEYWORDS_CLUSTER_DIR = "../Output/Clusters/Keywords"

TAG_CLUSTER_FILES = {
    ("Only_Rules", "All"):  os.path.join(TAGS_CLUSTER_DIR, "Clusters_Tags_Only_Rules_All.csv"),
    ("Only_Rules", "Min2"): os.path.join(TAGS_CLUSTER_DIR, "Clusters_Tags_Only_Rules_Min2.csv"),
    ("All_Guidelines", "All"):  os.path.join(TAGS_CLUSTER_DIR, "Clusters_Tags_All_Guidelines_All.csv"),
    ("All_Guidelines", "Min2"): os.path.join(TAGS_CLUSTER_DIR, "Clusters_Tags_All_Guidelines_Min2.csv"),
}

KEYWORD_CLUSTER_FILES = {
    ("Only_Rules", "All"):  os.path.join(KEYWORDS_CLUSTER_DIR, "Clusters_Keywords_Only_Rules_All.csv"),
    ("Only_Rules", "Min2"): os.path.join(KEYWORDS_CLUSTER_DIR, "Clusters_Keywords_Only_Rules_Min2.csv"),
    ("All_Guidelines", "All"):  os.path.join(KEYWORDS_CLUSTER_DIR, "Clusters_Keywords_All_Guidelines_All.csv"),
    ("All_Guidelines", "Min2"): os.path.join(KEYWORDS_CLUSTER_DIR, "Clusters_Keywords_All_Guidelines_Min2.csv"),
}

# Metavariables file (Rule code + meta columns)
METAVARS_FILE = "../../2. File Manipulation/Output/Metavariables/Metavariables.csv"

# Validation output
OUTPUT_BASE_DIR = "Output/Cluster_Validation"
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

# Graph & validation parameters
MIN_JACCARD = 0.05     # same threshold as clustering
STABILITY_RUNS = 10    # number of Louvain runs for stability


# --------------------------------------------------
# BASIC HELPERS
# --------------------------------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_metavars():
    """Load metavariables (Rule code + meta columns)."""
    return pd.read_csv(METAVARS_FILE, sep=None, engine="python")


def load_descriptor_matrix(descriptor_file: str):
    """
    Load binary descriptor matrix.
    Assumes:
      - first column = rule code
      - remaining columns = 0/1 descriptors
    Returns:
      df, rule_col, descriptor_cols
    """
    df = pd.read_csv(descriptor_file, sep=None, engine="python")
    rule_col = df.columns[0]
    descriptor_cols = list(df.columns[1:])
    df[descriptor_cols] = df[descriptor_cols].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0).astype(int)
    return df, rule_col, descriptor_cols


# --------------------------------------------------
# GRAPH CONSTRUCTION (JACCARD)
# --------------------------------------------------

def build_jaccard_graph(df: pd.DataFrame, descriptor_cols, min_occ: int):
    """
    Build a Jaccard-weighted graph from a binary descriptor matrix.
    Each node = descriptor, edges weighted by Jaccard similarity.
    Only descriptors with occurrence >= min_occ are kept.
    """
    # Descriptor x rule matrix
    X_full = df[descriptor_cols].T.to_numpy(dtype=int)  # shape: (n_descriptors, n_rules)
    desc_names_full = np.array(descriptor_cols)
    desc_freq_full = X_full.sum(axis=1)

    # Filter by occurrence
    mask = desc_freq_full >= min_occ
    X = X_full[mask]
    desc_names = desc_names_full[mask]
    desc_freq = desc_freq_full[mask]

    if len(desc_names) == 0:
        print("⚠️ No descriptors pass min_occ filter.")
        return None, None, None, None

    # Co-occurrence and Jaccard
    co_matrix = np.dot(X, X.T)  # |Ai ∩ Aj|
    np.fill_diagonal(co_matrix, 0)
    union_matrix = desc_freq[:, None] + desc_freq[None, :] - co_matrix  # |Ai ∪ Aj|
    jaccard_matrix = np.divide(
        co_matrix,
        union_matrix,
        out=np.zeros_like(co_matrix, dtype=float),
        where=union_matrix != 0,
    )

    # Build graph
    G = nx.Graph()
    G.add_nodes_from(desc_names)

    n = len(desc_names)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            w = jaccard_matrix[i, j]
            if w >= MIN_JACCARD:
                edges.append((desc_names[i], desc_names[j], float(w)))
    G.add_weighted_edges_from(edges)

    print(
        f"Graph built with {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
        f"(min_occ={min_occ}, MIN_JACCARD={MIN_JACCARD})"
    )

    return G, desc_names, jaccard_matrix, mask


# --------------------------------------------------
# CLUSTER LOADING & ALIGNMENT
# --------------------------------------------------

def load_cluster_assignments(cluster_file: str, descriptor_col: str):
    """
    Load a cluster CSV with columns:
      - descriptor_col ('Tag' or 'Keyword')
      - 'Cluster'
    Returns:
      df_clusters
    """
    df_clusters = pd.read_csv(cluster_file, sep=None, engine="python")
    if descriptor_col not in df_clusters.columns:
        raise ValueError(f"Cluster file {cluster_file} must contain column '{descriptor_col}'.")
    if "Cluster" not in df_clusters.columns:
        raise ValueError(f"Cluster file {cluster_file} must contain column 'Cluster'.")
    return df_clusters


def align_clusters_and_graph(desc_names, df_clusters, descriptor_col: str):
    """
    Restrict to descriptors that exist in both the Jaccard graph and cluster file.
    Returns:
      valid_nodes (sorted list)
      labels (cluster labels aligned to valid_nodes)
      cluster_ids (sorted unique cluster labels)
    """
    graph_nodes = set(desc_names)
    cluster_nodes = set(df_clusters[descriptor_col])
    common = sorted(graph_nodes & cluster_nodes)

    if len(common) < 2:
        print("⚠️ Fewer than 2 descriptors in intersection of graph & clusters.")
        return [], np.array([]), []

    # Map node -> cluster id (keep original cluster labeling)
    cluster_map = dict(zip(df_clusters[descriptor_col], df_clusters["Cluster"]))
    labels = np.array([cluster_map[n] for n in common])
    unique_clusters = sorted(set(labels))

    return common, labels, unique_clusters


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def compute_modularity(G: nx.Graph, valid_nodes, labels):
    """Compute modularity for the given subgraph & clustering."""
    if len(valid_nodes) < 2 or len(set(labels)) < 2:
        return np.nan

    G_sub = G.subgraph(valid_nodes).copy()
    part = {node: int(label) for node, label in zip(valid_nodes, labels)}
    return community_louvain.modularity(part, G_sub, weight="weight")


def compute_intra_inter_jaccard(desc_names, jaccard_matrix, valid_nodes, labels):
    """
    Compute mean intra-cluster and inter-cluster Jaccard similarity.
    """
    name_to_idx = {name: i for i, name in enumerate(desc_names)}
    labels = np.array(labels)

    intra_vals = []
    inter_vals = []

    # Group by cluster
    from collections import defaultdict
    clusters = defaultdict(list)
    for node, lab in zip(valid_nodes, labels):
        clusters[lab].append(node)

    # Intra-cluster
    for lab, nodes in clusters.items():
        idxs = [name_to_idx[n] for n in nodes if n in name_to_idx]
        if len(idxs) < 2:
            continue
        idxs = np.array(idxs)
        sub_mat = jaccard_matrix[np.ix_(idxs, idxs)]
        # upper triangle only
        triu_idx = np.triu_indices_from(sub_mat, k=1)
        vals = sub_mat[triu_idx]
        if vals.size > 0:
            intra_vals.extend(vals.tolist())

    # Inter-cluster
    cluster_labels = sorted(clusters.keys())
    for i in range(len(cluster_labels)):
        for j in range(i + 1, len(cluster_labels)):
            ci = cluster_labels[i]
            cj = cluster_labels[j]
            idxs_i = [name_to_idx[n] for n in clusters[ci] if n in name_to_idx]
            idxs_j = [name_to_idx[n] for n in clusters[cj] if n in name_to_idx]
            if not idxs_i or not idxs_j:
                continue
            sub_mat = jaccard_matrix[np.ix_(idxs_i, idxs_j)]
            vals = sub_mat.flatten()
            if vals.size > 0:
                inter_vals.extend(vals.tolist())

    mean_intra = float(np.mean(intra_vals)) if intra_vals else np.nan
    mean_inter = float(np.mean(inter_vals)) if inter_vals else np.nan
    return mean_intra, mean_inter


def compute_silhouette(jaccard_matrix, desc_names, valid_nodes, labels):
    """
    Silhouette score using precomputed Jaccard distance.
    """
    if len(valid_nodes) < 2 or len(set(labels)) < 2:
        return np.nan

    name_to_idx = {name: i for i, name in enumerate(desc_names)}
    idxs = [name_to_idx[n] for n in valid_nodes if n in name_to_idx]
    if len(idxs) < 2:
        return np.nan

    idxs = np.array(idxs)
    sim_sub = jaccard_matrix[np.ix_(idxs, idxs)]
    dist_sub = 1.0 - sim_sub
    np.fill_diagonal(dist_sub, 0.0)


    try:
        score = silhouette_score(dist_sub, labels, metric="precomputed")
    except Exception as e:
        print(f"⚠️ Silhouette computation failed: {e}")
        score = np.nan
    return float(score)


def compute_stability(G: nx.Graph, valid_nodes, base_labels):
    """
    Run Louvain multiple times and compare to base_labels
    using Adjusted Rand Index (ARI).
    """
    if len(valid_nodes) < 2 or len(set(base_labels)) < 2:
        return np.nan, np.nan

    G_sub = G.subgraph(valid_nodes).copy()
    base_part = {n: int(l) for n, l in zip(valid_nodes, base_labels)}
    base_labels_arr = np.array([base_part[n] for n in valid_nodes])

    aris = []
    for seed in range(1, STABILITY_RUNS + 1):
        part = community_louvain.best_partition(G_sub, random_state=seed, weight="weight")
        labels_run = np.array([part[n] for n in valid_nodes])
        ari = adjusted_rand_score(base_labels_arr, labels_run)
        aris.append(ari)

    return float(np.mean(aris)), float(np.std(aris))


def compute_meta_purity(descriptor_file, df_clusters, descriptor_col, meta_df):
    """
    For each cluster, compute mean value of each meta variable
    over all rules that contain at least one descriptor from that cluster.
    Also compute global meta means.
    Returns:
      df_meta_means (Cluster rows + 'GLOBAL' row)
    """
    df_desc, rule_col, descriptor_cols = load_descriptor_matrix(descriptor_file)
    merged = df_desc.merge(meta_df, left_on=rule_col, right_on=meta_df.columns[0], how="left")

    meta_cols = [c for c in merged.columns if c not in [rule_col, meta_df.columns[0]] + descriptor_cols]
    if not meta_cols:
        return pd.DataFrame()

    # Global means
    global_means = merged[meta_cols].apply(pd.to_numeric, errors="coerce").mean()

    from collections import defaultdict
    cluster_to_descs = defaultdict(list)
    for _, row in df_clusters.iterrows():
        cluster_to_descs[row["Cluster"]].append(row[descriptor_col])

    rows = []
    for cluster_id, descs in sorted(cluster_to_descs.items()):
        existing = [d for d in descs if d in descriptor_cols]
        if not existing:
            continue
        mask = (merged[existing].sum(axis=1) > 0)
        if not mask.any():
            continue
        subset = merged.loc[mask, meta_cols].apply(pd.to_numeric, errors="coerce")
        means = subset.mean()
        row = {"Cluster": cluster_id}
        for m in meta_cols:
            row[m] = means.get(m, np.nan)
        rows.append(row)

    df_cluster_means = pd.DataFrame(rows)

    # Add GLOBAL row
    if not df_cluster_means.empty:
        global_row = {"Cluster": "GLOBAL"}
        for m in meta_cols:
            global_row[m] = global_means.get(m, np.nan)
        df_cluster_means = pd.concat(
            [df_cluster_means, pd.DataFrame([global_row])],
            ignore_index=True,
        )

    return df_cluster_means


# --------------------------------------------------
# VALIDATION FOR ONE (kind, scope, cluster_set)
# --------------------------------------------------

def validate_descriptor_clustering(
    kind: str,
    scope: str,
    cluster_set: str,
    descriptor_file: str,
    cluster_file: str,
    out_dir: str,
    meta_all: pd.DataFrame,
):
    """
    kind: 'Tags' or 'Keywords'
    scope: 'Only_Rules' or 'All_Guidelines'
    cluster_set: 'All' or 'Min2'
    """
    print(f"\n=== VALIDATION [{kind}] — {scope} / {cluster_set} ===")
    ensure_dir(out_dir)

    # Occurrence threshold matching clustering
    min_occ = 2 if cluster_set == "Min2" else 1

    # ---- Load descriptor matrix & graph ----
    df_desc, rule_col, descriptor_cols = load_descriptor_matrix(descriptor_file)
    G, desc_names, jaccard_matrix, mask = build_jaccard_graph(df_desc, descriptor_cols, min_occ=min_occ)

    if G is None or desc_names is None:
        print("⚠️ Skipping: graph could not be built.")
        return

    # ---- Load clusters ----
    desc_col_name = "Tag" if kind == "Tags" else "Keyword"
    df_clusters = load_cluster_assignments(cluster_file, descriptor_col=desc_col_name)

    # ---- Align clusters with graph ----
    valid_nodes, labels, cluster_ids = align_clusters_and_graph(desc_names, df_clusters, desc_col_name)
    if len(valid_nodes) == 0:
        print("⚠️ Skipping: no valid nodes after alignment.")
        return

    # ---- Global metrics ----
    modularity = compute_modularity(G, valid_nodes, labels)
    mean_intra, mean_inter = compute_intra_inter_jaccard(desc_names, jaccard_matrix, valid_nodes, labels)
    silhouette = compute_silhouette(jaccard_matrix, desc_names, valid_nodes, labels)
    stability_mean, stability_std = compute_stability(G, valid_nodes, labels)

    # ---- Cluster size summary ----
    from collections import Counter
    cluster_size_counter = Counter(labels)
    cluster_sizes = pd.DataFrame(
        [{"Cluster": cid, "Size": cluster_size_counter[cid]} for cid in sorted(cluster_size_counter.keys())]
    )

    # ---- Meta-variable purity ----
    df_meta_means = compute_meta_purity(descriptor_file, df_clusters, desc_col_name, meta_all)

    # ---- Assemble summary table ----
    summary_rows = [{
        "Kind": kind,
        "Scope": scope,
        "ClusterSet": cluster_set,
        "MinOccurrence": min_occ,
        "NumDescriptorsInGraph": G.number_of_nodes(),
        "NumEdges": G.number_of_edges(),
        "NumDescriptorsAligned": len(valid_nodes),
        "NumClusters": len(cluster_ids),
        "Modularity": modularity,
        "MeanIntraJaccard": mean_intra,
        "MeanInterJaccard": mean_inter,
        "Silhouette_Jaccard": silhouette,
        "Stability_ARI_Mean": stability_mean,
        "Stability_ARI_Std": stability_std,
    }]
    df_summary = pd.DataFrame(summary_rows)

    # ---- Save to Excel ----
    out_name = f"Validation_{kind}_{scope}_{cluster_set}.xlsx"
    out_path = os.path.join(out_dir, out_name)

    with pd.ExcelWriter(out_path) as writer:
        df_summary.to_excel(writer, sheet_name="Summary", index=False)
        cluster_sizes.to_excel(writer, sheet_name="Cluster_Sizes", index=False)
        df_clusters.to_excel(writer, sheet_name="Cluster_Assignments", index=False)
        if not df_meta_means.empty:
            df_meta_means.to_excel(writer, sheet_name="Meta_Purity", index=False)

    print(f"✅ Validation report saved → {out_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    print("=== Cluster validation for Tags & Keywords (Jaccard + Louvain) ===")

    meta_all = load_metavars()

    # Where to store per-kind outputs
    out_tags_dir = os.path.join(OUTPUT_BASE_DIR, "Tags")
    out_kw_dir   = os.path.join(OUTPUT_BASE_DIR, "Keywords")
    ensure_dir(out_tags_dir)
    ensure_dir(out_kw_dir)

    # TAGS
    validate_descriptor_clustering(
        kind="Tags",
        scope="Only_Rules",
        cluster_set="All",
        descriptor_file=TAGS_ONLY_RULES_FILE,
        cluster_file=TAG_CLUSTER_FILES[("Only_Rules", "All")],
        out_dir=out_tags_dir,
        meta_all=meta_all,
    )
    validate_descriptor_clustering(
        kind="Tags",
        scope="Only_Rules",
        cluster_set="Min2",
        descriptor_file=TAGS_ONLY_RULES_FILE,
        cluster_file=TAG_CLUSTER_FILES[("Only_Rules", "Min2")],
        out_dir=out_tags_dir,
        meta_all=meta_all,
    )
    validate_descriptor_clustering(
        kind="Tags",
        scope="All_Guidelines",
        cluster_set="All",
        descriptor_file=TAGS_ALL_GUIDELINES_FILE,
        cluster_file=TAG_CLUSTER_FILES[("All_Guidelines", "All")],
        out_dir=out_tags_dir,
        meta_all=meta_all,
    )
    validate_descriptor_clustering(
        kind="Tags",
        scope="All_Guidelines",
        cluster_set="Min2",
        descriptor_file=TAGS_ALL_GUIDELINES_FILE,
        cluster_file=TAG_CLUSTER_FILES[("All_Guidelines", "Min2")],
        out_dir=out_tags_dir,
        meta_all=meta_all,
    )

    # KEYWORDS
    validate_descriptor_clustering(
        kind="Keywords",
        scope="Only_Rules",
        cluster_set="All",
        descriptor_file=KEYWORDS_ONLY_RULES_FILE,
        cluster_file=KEYWORD_CLUSTER_FILES[("Only_Rules", "All")],
        out_dir=out_kw_dir,
        meta_all=meta_all,
    )
    validate_descriptor_clustering(
        kind="Keywords",
        scope="Only_Rules",
        cluster_set="Min2",
        descriptor_file=KEYWORDS_ONLY_RULES_FILE,
        cluster_file=KEYWORD_CLUSTER_FILES[("Only_Rules", "Min2")],
        out_dir=out_kw_dir,
        meta_all=meta_all,
    )
    validate_descriptor_clustering(
        kind="Keywords",
        scope="All_Guidelines",
        cluster_set="All",
        descriptor_file=KEYWORDS_ALL_GUIDELINES_FILE,
        cluster_file=KEYWORD_CLUSTER_FILES[("All_Guidelines", "All")],
        out_dir=out_kw_dir,
        meta_all=meta_all,
    )
    validate_descriptor_clustering(
        kind="Keywords",
        scope="All_Guidelines",
        cluster_set="Min2",
        descriptor_file=KEYWORDS_ALL_GUIDELINES_FILE,
        cluster_file=KEYWORD_CLUSTER_FILES[("All_Guidelines", "Min2")],
        out_dir=out_kw_dir,
        meta_all=meta_all,
    )

    print("\n✅ All cluster validation reports generated.")
