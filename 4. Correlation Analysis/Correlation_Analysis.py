import os
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, rankdata

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

# Metavariables file from earlier split: Rule code + meta cols (Severity, Likelihood, etc.)
METAVARS_FILE = "../2. Data structuring and Feature Extraction/Output/Metavariables/Metavariables.csv"

# Phase 1 data files (binary matrices, no meta)
P1_TAGS_ONLY_RULES_FILE      = "../2. Data structuring and Feature Extraction/Output/Phase 1/Extracted_Tags_Only_Rules.csv"
P1_TAGS_ALL_GUIDELINES_FILE  = "../2. Data structuring and Feature Extraction/Output/Phase 1/Extracted_Tags_All_Guidelines.csv"

# Phase 2 data files (binary matrices, no meta)
P2_TAGS_ONLY_RULES_FILE     = "../2. Data structuring and Feature Extraction/Output/Phase 2/Extracted_Tags_Only_Rules.csv"
P2_TAGS_ALL_GUIDELINES_FILE = "../2. Data structuring and Feature Extraction/Output/Phase 2/Extracted_Tags_All_Guidelines.csv"

# Cluster files (as produced by your clustering scripts)
P1_CLUSTER_DIR     = "../3. Clustering/Output/Clusters/Phase 1"
P2_CLUSTER_DIR = "../3. Clustering/Output/Clusters/Phase 2"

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

# Output base dirs
OUTPUT_P1_DIR     = "Output/Correlation_Results/Phase 1"
OUTPUT_P2_DIR = "Output/Correlation_Results/Phase 2"
os.makedirs(OUTPUT_P1_DIR, exist_ok=True)
os.makedirs(OUTPUT_P2_DIR, exist_ok=True)

# Meta variable names (must match columns in METAVARS_FILE)
BINARY_METAS   = ["Detectable", "Repairable", "Tools listed", "Program semantics needed"]
SPEARMAN_METAS = ["Severity", "Likelihood", "Priority"]

# Toggle if you want to print ranks for debugging
DEBUG_SPEARMAN = False


# --------------------------------------------------
# Stats helpers
# --------------------------------------------------
def spearman_correlation(x, y, debug_name=None):
    """
    Spearman correlation + p-value. Handles constant vectors -> (nan, nan).
    Optionally prints ranks if DEBUG_SPEARMAN is True.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    # Detect constant vectors
    if x.size == 0 or y.size == 0 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan, np.nan

    if DEBUG_SPEARMAN and debug_name:
        x_ranks = rankdata(x)
        y_ranks = rankdata(y)
        print("\n=== SPEARMAN DEBUG:", debug_name, "===")
        print("Raw X:", x.tolist())
        print("Rank(X):", x_ranks.tolist())
        print("Raw Y:", y.tolist())
        print("Rank(Y):", y_ranks.tolist())
        print()

    rho, p = spearmanr(x, y)
    return rho, p


# --------------------------------------------------
# Data helpers
# --------------------------------------------------
def load_metavars():
    return pd.read_csv(METAVARS_FILE, sep=None, engine="python")


def merge_descriptors_with_meta(descriptor_file, meta_df):
    """
    Generic merger: binary descriptor matrix (first col = rule code) + metavariables.
    """
    df_desc = pd.read_csv(descriptor_file, sep=None, engine="python")
    rule_col = df_desc.columns[0]
    df_merged = df_desc.merge(meta_df, on=rule_col, how="left")
    return df_merged, rule_col


def load_cluster_map(cluster_file, descriptor_column_name):
    """
    Load a cluster file and return {cluster_id: [descriptor1, descriptor2, ...]}.
    descriptor_column_name: 'Phase 1' / 'Phase 2' based on your cluster files' column naming.
    """
    df_clusters = pd.read_csv(cluster_file, sep=None, engine="python")
    if descriptor_column_name not in df_clusters.columns:
        raise ValueError(
            f"Cluster file {cluster_file} must contain column '{descriptor_column_name}'. "
            f"Columns found: {list(df_clusters.columns)}"
        )
    if "Cluster" not in df_clusters.columns:
        raise ValueError(f"Cluster file {cluster_file} must contain column 'Cluster'.")
    return df_clusters.groupby("Cluster")[descriptor_column_name].apply(list).to_dict()


def build_cluster_binary_matrix(df, descriptor_cols, cluster_map):
    """
    Given df with descriptor_cols as binary 0/1 columns and cluster_map {cluster_id: [descriptors]},
    return a DataFrame with columns 'Cluster_<id>' giving 0/1 per guideline.
    """
    clusters_binary = pd.DataFrame(index=df.index)
    for cluster_id, descs in cluster_map.items():
        col_name = f"Cluster_{cluster_id}"
        existing = [d for d in descs if d in descriptor_cols]
        if not existing:
            clusters_binary[col_name] = 0
        else:
            clusters_binary[col_name] = (df[existing].sum(axis=1) > 0).astype(int)
    return clusters_binary


# --------------------------------------------------
# Correlation core (SPEARMAN ONLY)
# --------------------------------------------------
def compute_spearman_for_matrix(
    df,
    predictors,
    outcome_vars,
    label_predictor_type,
    scope,
    cluster_set,
):
    """
    df: DataFrame with predictors + meta variables.
    predictors: list of predictor column names (tags/keywords or clusters).
    outcome_vars: list of meta outcomes to correlate against (binary + ordinal + numeric).
    """
    rows = []

    for outcome in outcome_vars:
        if outcome not in df.columns:
            continue

        # Coerce outcome to numeric; leave NaN if missing/non-numeric
        y = pd.to_numeric(df[outcome], errors="coerce").values

        for pred in predictors:
            x = pd.to_numeric(df[pred], errors="coerce").fillna(0).values

            corr, pval = spearman_correlation(
                x, y,
                debug_name=f"{label_predictor_type}:{pred} vs {outcome}"
            )
            rows.append(
                {
                    "Scope": scope,
                    "ClusterSet": cluster_set,
                    "Outcome": outcome,
                    label_predictor_type: pred,
                    "Correlation": corr,
                    "P_value": pval,
                }
            )
    return rows


# --------------------------------------------------
# GENERIC RUNNER FOR P1 / P2
# --------------------------------------------------
def run_descriptor_for(kind, scope, cluster_set, meta_all):
    """
    kind: 'P1' or 'P2'
    scope: 'Only_Rules' or 'All_Guidelines'
    cluster_set: 'All' or 'Min2'
    meta_all: metavariables dataframe
    """
    print(f"\n=== {kind.upper()} — {scope} / {cluster_set} ===")

    # --- Resolve paths and labels based on kind + scope ---
    if kind == "P1":
        descriptor_file = P1_TAGS_ONLY_RULES_FILE if scope == "Only_Rules" else P1_TAGS_ALL_GUIDELINES_FILE
        cluster_file = P1_CLUSTER_FILES[(scope, cluster_set)]
        descriptor_label = "Phase 1"
        output_dir = OUTPUT_P1_DIR
        out_prefix = "P1"
    else:  # kind == "P2"
        descriptor_file = P2_TAGS_ONLY_RULES_FILE if scope == "Only_Rules" else P2_TAGS_ALL_GUIDELINES_FILE
        cluster_file = P2_CLUSTER_FILES[(scope, cluster_set)]
        descriptor_label = "Phase 2"
        output_dir = OUTPUT_P2_DIR
        out_prefix = "P2"

    # --- Merge descriptors with metavariables ---
    df_merged, rule_col = merge_descriptors_with_meta(descriptor_file, meta_all)

    # Descriptor columns = all after rule_col, before meta columns
    n_meta_cols = meta_all.shape[1] - 1  # exclude rule column
    n_total_cols = df_merged.shape[1]
    n_desc_cols = n_total_cols - 1 - n_meta_cols
    desc_cols = df_merged.columns[1 : 1 + n_desc_cols]

    # Ensure predictor columns are numeric 0/1
    df_merged[desc_cols] = df_merged[desc_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    # Outcomes: Spearman for *all* meta variables you care about
    # (binary + ordinal/numeric)
    if scope == "Only_Rules":
        outcome_vars = [m for m in (BINARY_METAS + SPEARMAN_METAS) if m in df_merged.columns]
    else:
        # Keep your prior restriction for All_Guidelines (adjust if you want more)
        outcome_vars = [m for m in ["Tools listed", "Program semantics needed"] if m in df_merged.columns]

    # --- Descriptor-level correlations ---
    desc_rows = compute_spearman_for_matrix(
        df=df_merged,
        predictors=list(desc_cols),
        outcome_vars=outcome_vars,
        label_predictor_type=descriptor_label,
        scope=scope,
        cluster_set=cluster_set,
    )

    # --- Cluster-level correlations ---
    cluster_map = load_cluster_map(cluster_file, descriptor_column_name=descriptor_label)
    df_clusters_binary = build_cluster_binary_matrix(df_merged, desc_cols, cluster_map)
    df_cluster = pd.concat([df_clusters_binary, df_merged], axis=1)

    cluster_rows = compute_spearman_for_matrix(
        df=df_cluster,
        predictors=list(df_clusters_binary.columns),
        outcome_vars=outcome_vars,
        label_predictor_type="Cluster",
        scope=scope,
        cluster_set=cluster_set,
    )

    # --- Build DataFrames and save ---
    df_desc = pd.DataFrame(desc_rows)
    df_cluster_out = pd.DataFrame(cluster_rows)

    if not df_desc.empty:
        df_desc.sort_values(["Outcome", "Correlation"], ascending=[True, False], inplace=True)
    if not df_cluster_out.empty:
        df_cluster_out.sort_values(["Outcome", "Correlation"], ascending=[True, False], inplace=True)

    out_name = f"{out_prefix}_{scope}_{cluster_set}.xlsx"
    out_path = os.path.join(output_dir, out_name)

    with pd.ExcelWriter(out_path) as writer:
        if kind == "P1":
            desc_sheet = "Phase_1_Spearman"
        else:
            desc_sheet = "Phase_2_Spearman"

        df_desc.to_excel(writer, sheet_name=desc_sheet, index=False)
        df_cluster_out.to_excel(writer, sheet_name="Cluster_Spearman", index=False)

    print(f"✅ Saved {kind.lower()} Spearman results for {scope} / {cluster_set} → {out_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------
if __name__ == "__main__":
    print("=== Spearman correlation analysis (all variables) ===")

    meta_all = load_metavars()

    combos = [
        ("Only_Rules",    "All"),
        ("Only_Rules",    "Min2"),
        ("All_Guidelines","All"),
        ("All_Guidelines","Min2"),
    ]

    # 4 combinations for P1
    for scope, cluster_set in combos:
        run_descriptor_for("P1", scope, cluster_set, meta_all)

    # 4 combinations for P2
    for scope, cluster_set in combos:
        run_descriptor_for("P2", scope, cluster_set, meta_all)

    print("\n✅ All P1 & P2 Spearman runs completed.")
