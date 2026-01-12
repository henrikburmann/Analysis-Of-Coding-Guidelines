import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Try UMAP (optional)
try:
    import umap.umap_ as umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("⚠️ UMAP not installed; UMAP visualizations will be skipped.")

# -----------------------------------
# CONFIG
# -----------------------------------


P1_TAGS_ALL_GUIDELINES_FILE = "../2. Data structuring and Feature Descriptor Extraction/Output/Phase 1/Extracted_Tags_All_Guidelines.csv"
P1_TAGS_ONLY_RULES_FILE     = "../2. Data structuring and Feature Descriptor Extraction/Output/Phase 1/Extracted_Tags_Only_Rules.csv"

P2_TAGS_ALL_GUIDELINES_FILE = "../2. Data structuring and Feature Descriptor Extraction/Output/Phase 2/Extracted_Tags_All_Guidelines.csv"
P2_TAGS_ONLY_RULES_FILE     = "../2. Data structuring and Feature Descriptor Extraction/Output/Phase 2/Extracted_Tags_Only_Rules.csv"
P1_CLUSTER_DIR = "Output/Clusters/Phase 1"
P2_CLUSTER_DIR = "Output/Clusters/Phase 2"

P1_CLUSTER_FILES = {
    ("Only_Rules", "All"):  os.path.join(P1_CLUSTER_DIR, "Clusters_P1_Only_Rules_All.csv"),
    ("Only_Rules", "Min2"): os.path.join(P1_CLUSTER_DIR, "Clusters_P1_Only_Rules_Min2.csv"),
    ("All_Guidelines", "All"):  os.path.join(P1_CLUSTER_DIR, "Clusters_P1_All_Guidelines_All.csv"),
    ("All_Guidelines", "Min2"): os.path.join(P1_CLUSTER_DIR, "Clusters_P1_All_Guidelines_Min2.csv"),
}

P2_CLUSTER_FILES = {
    ("Only_Rules", "All"):  os.path.join(P2_CLUSTER_DIR, "Clusters_P2_Only_Rules_All.csv"),
    ("Only_Rules", "Min2"): os.path.join(P2_CLUSTER_DIR, "Clusters_P2_Only_Rules_Min2.csv"),
    ("All_Guidelines", "All"):  os.path.join(P2_CLUSTER_DIR, "Clusters_P2_All_Guidelines_All.csv"),
    ("All_Guidelines", "Min2"): os.path.join(P2_CLUSTER_DIR, "Clusters_P2_All_Guidelines_Min2.csv"),
}
# Which embedding methods to run
# Options: "pca", "tsne", "umap"
EMBEDDING_METHODS = ["pca", "tsne", "umap"]

# Output directory for visualizations
OUTPUT_BASE_DIR = "../Output/Visualization/Cluster_Scatter"
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)


# -----------------------------------
# UTIL
# -----------------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_descriptor_matrix(descriptor_file: str) -> pd.DataFrame:
    df = pd.read_csv(descriptor_file, sep=None, engine="python")
    if df.shape[1] < 2:
        raise ValueError(f"Descriptor file {descriptor_file} has fewer than 2 columns.")
    return df


def build_descriptor_matrix(df: pd.DataFrame):
    """
    From descriptor matrix (rows = rules, cols = [RuleCode, desc1..])
    make:
      - X: (n_descriptors x n_rules) binary matrix
      - descriptor_names: list of descriptor names
    """
    desc_cols = df.columns[1:]
    X = df[desc_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy().T
    descriptor_names = list(desc_cols)
    return X, descriptor_names


def embed_descriptors(X: np.ndarray, method: str) -> np.ndarray:
    """
    Compute a 2D embedding of the descriptor-by-rule matrix X.

    X shape: (n_descriptors, n_rules)
    """
    if X.shape[0] < 2 or X.shape[1] < 2:
        raise ValueError(f"Not enough descriptors ({X.shape[0]}) or rules ({X.shape[1]}) for {method.upper()}.")

    if method == "pca":
        pca = PCA(n_components=2, random_state=42)
        return pca.fit_transform(X)

    elif method == "tsne":
        tsne = TSNE(
            n_components=2,
            random_state=42,
            init="pca",
            learning_rate="auto",
            perplexity=min(30, max(5, X.shape[0] // 10)),
        )
        return tsne.fit_transform(X)

    elif method == "umap":
        if not HAS_UMAP:
            raise RuntimeError("UMAP not available. Install umap-learn to use this method.")
        reducer = umap.UMAP(
            n_components=2,
            random_state=42,
            metric="cosine",
            n_neighbors=min(15, max(5, X.shape[0] // 5)),
        )
        return reducer.fit_transform(X)

    else:
        raise ValueError(f"Unknown embedding method: {method}")


def load_cluster_labels(cluster_file: str, entity_col_name: str) -> pd.DataFrame:
    """
    Load cluster file with columns [entity_col_name, Cluster].
    """
    if not os.path.isfile(cluster_file):
        raise FileNotFoundError(f"Cluster file not found: {cluster_file}")

    df_clusters = pd.read_csv(cluster_file, sep=None, engine="python")
    if entity_col_name not in df_clusters.columns or "Cluster" not in df_clusters.columns:
        raise ValueError(
            f"Cluster file {cluster_file} must contain '{entity_col_name}' and 'Cluster' columns."
        )
    return df_clusters[[entity_col_name, "Cluster"]]


def plot_descriptor_scatter(
    df_emb: pd.DataFrame,
    kind: str,
    scope: str,
    cluster_set: str,
    method: str,
    out_path: str,
):
    """
    df_emb columns: ['Descriptor', 'x', 'y', 'Cluster']
    kind: 'Tags' or 'Keywords'
    scope: 'Only_Rules' or 'All_Guidelines'
    cluster_set: 'All' or 'Min2'
    method: 'pca' / 'tsne' / 'umap'
    """
    if df_emb.empty:
        print(f"⚠️ No descriptors to plot for {kind} {scope} {cluster_set} ({method}).")
        return

    plt.figure(figsize=(8, 6))

    clusters = sorted(df_emb["Cluster"].dropna().unique())
    for cid in clusters:
        subset = df_emb[df_emb["Cluster"] == cid]
        plt.scatter(
            subset["x"],
            subset["y"],
            s=30,
            alpha=0.8,
            label=f"Cluster {cid}",
        )

    method_label = method.upper()
    plt.title(f"{kind} clusters – {scope} ({cluster_set}) [{method_label}]")
    plt.xlabel(f"{method_label} component 1")
    plt.ylabel(f"{method_label} component 2")
    plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"✅ Saved scatter plot: {out_path}")


def process_one_case(kind: str, scope: str, cluster_set: str):
    """
    kind: 'P1' or 'P2'
    scope: 'Only_Rules' or 'All_Guidelines'
    cluster_set: 'All' or 'Min2'
    For each method in EMBEDDING_METHODS, creates a scatter plot.
    """
    print(f"\n=== {kind} – {scope} / {cluster_set} ===")

    # Pick descriptor file and cluster file
    if kind == "P1":
        descriptor_file = P1_TAGS_ONLY_RULES_FILE if scope == "Only_Rules" else P1_TAGS_ALL_GUIDELINES_FILE
        cluster_file = P1_CLUSTER_FILES[(scope, cluster_set)]
        entity_col_name = "Tag"
    else:
        descriptor_file = P2_TAGS_ONLY_RULES_FILE if scope == "Only_Rules" else P2_TAGS_ALL_GUIDELINES_FILE = "../2. File Manipulation/Output/Phase 2/Extracted_Tags_All_Guidelines.csv"
        cluster_file = P2_CLUSTER_FILES[(scope, cluster_set)]
        entity_col_name = "Tag"
        
    print(f"  Descriptor file: {descriptor_file}")
    print(f"  Cluster file:    {cluster_file}")

    # Load descriptor matrix
    try:
        df_desc = load_descriptor_matrix(descriptor_file)
    except Exception as e:
        print(f"⚠️ Skipping {kind} {scope} {cluster_set} – cannot load descriptor matrix: {e}")
        return

    # Build descriptor x rule matrix
    try:
        X, descriptor_names = build_descriptor_matrix(df_desc)
    except Exception as e:
        print(f"⚠️ Skipping {kind} {scope} {cluster_set} – cannot build matrix: {e}")
        return

    # Load cluster labels and merge
    try:
        df_clusters = load_cluster_labels(cluster_file, entity_col_name=entity_col_name)
    except Exception as e:
        print(f"⚠️ Skipping {kind} {scope} {cluster_set} – cannot load cluster labels: {e}")
        return

    # Base embedding info (descriptor names)
    df_base = pd.DataFrame({"Descriptor": descriptor_names})

    # Make output dir
    out_dir = os.path.join(OUTPUT_BASE_DIR, kind, f"{scope}_{cluster_set}")
    ensure_dir(out_dir)

    # Run all requested methods
    for method in EMBEDDING_METHODS:
        if method == "umap" and not HAS_UMAP:
            print(f"⚠️ Skipping UMAP for {kind} {scope} {cluster_set}; umap-learn not installed.")
            continue

        print(f"  → Embedding method: {method.upper()}")

        try:
            X_2d = embed_descriptors(X, method)
        except Exception as e:
            print(f"⚠️ Skipping method {method.upper()} for {kind} {scope} {cluster_set}: {e}")
            continue

        df_emb = df_base.copy()
        df_emb["x"] = X_2d[:, 0]
        df_emb["y"] = X_2d[:, 1]

        df_merged = df_emb.merge(
            df_clusters,
            left_on="Descriptor",
            right_on=entity_col_name,
            how="left",
        )

        if df_merged["Cluster"].isna().all():
            print(f"⚠️ No descriptors have cluster assignments for {kind} {scope} {cluster_set} ({method}).")
            continue

        df_plot = df_merged[["Descriptor", "x", "y", "Cluster"]].dropna(subset=["Cluster"])

        out_name = f"{kind}_Clusters_{scope}_{cluster_set}_{method.upper()}_Scatter.png"
        out_path = os.path.join(out_dir, out_name)

        plot_descriptor_scatter(
            df_emb=df_plot,
            kind=kind,
            scope=scope,
            cluster_set=cluster_set,
            method=method,
            out_path=out_path,
        )


# -----------------------------------
# MAIN
# -----------------------------------

if __name__ == "__main__":

    kinds = ["P1", "P2"]
    scopes = ["Only_Rules", "All_Guidelines"]
    cluster_sets = ["All", "Min2"]

    for kind in kinds:
        for scope in scopes:
            for cluster_set in cluster_sets:
                process_one_case(kind, scope, cluster_set)

    print("\n✅ All cluster visualizations generated.")
