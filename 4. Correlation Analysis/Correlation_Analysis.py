import os
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, spearmanr

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

# Metavariables file from earlier split: Rule code + meta cols (Severity, Likelihood, etc.)
METAVARS_FILE = "../2. File Manipulation/Output/Metavariables/Metavariables.csv"

# Phase 1 data files (binary matrices, no meta)
P1_TAGS_ONLY_RULES_FILE      = "../2. File Manipulation/Output/Phase 1/Extracted_Tags_Only_Rules.csv"
P1_TAGS_ALL_GUIDELINES_FILE  = "../2. File Manipulation/Output/Phase 1/Extracted_Tags_All_Guidelines.csv"

# Phase 2 data files (binary matrices, no meta)
P2_TAGS_ONLY_RULES_FILE     = "../2. File Manipulation/Output/Phase 2/Extracted_Tags_Only_Rules.csv"
P2_TAGS_ALL_GUIDELINES_FILE = "../2. File Manipulation/Output/Phase 2/Extracted_Tags_All_Guidelines.csv"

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

# Output base dirs – 4 files for tags, 4 for keywords
OUTPUT_P1_DIR     = "Output/Correlation_Results/Phase 1"
OUTPUT_P2_DIR = "Output/Correlation_Results/Phase 2"
os.makedirs(OUTPUT_P1_DIR, exist_ok=True)
os.makedirs(OUTPUT_P2_DIR, exist_ok=True)

# Meta variable names (must match columns in METAVARS_FILE)
BINARY_METAS   = ["Detectable", "Repairable", "Tools listed", "Program semantics needed"]
SPEARMAN_METAS = ["Severity", "Likelihood", "Priority"]


# --------------------------------------------------
# Stats helpers
# --------------------------------------------------
def phi_correlation(x, y):
    """
    Compute phi coefficient and p-value via chi-square test
    for two binary vectors x, y (0/1).
    """ 
    x = np.asarray(x)
    y = np.asarray(y)

    a = np.sum((x == 1) & (y == 1))
    b = np.sum((x == 1) & (y == 0))
    c = np.sum((x == 0) & (y == 1))
    d = np.sum((x == 0) & (y == 0))

    table = np.array([[a, b],
                      [c, d]])

    if np.any(table.sum(axis=0) == 0) or np.any(table.sum(axis=1) == 0):
        return np.nan, np.nan

    chi2, p, _, _ = chi2_contingency(table, correction=False)
    n = table.sum()
    phi = np.sqrt(chi2 / n)

    # Sign based on odds ratio
    odds_num = a * d
    odds_den = b * c
    odds_ratio = (odds_num / odds_den) if odds_den != 0 else np.inf
    if odds_ratio < 1:
        phi = -phi

    return phi, p


def spearman_correlation(x, y):
    """
    Spearman rank correlation between x and y.
    Returns (rho, p).
    """
    x = np.asarray(x)
    y = np.asarray(y)
    if np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan, np.nan
    rho, p = spearmanr(x, y)
    return rho, p


# --------------------------------------------------
# Data helpers
# --------------------------------------------------
def load_metavars():
    meta = pd.read_csv(METAVARS_FILE, sep=None, engine="python")
    return meta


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
    descriptor_column_name: 'Tag' or 'Keyword'
    """
    df_clusters = pd.read_csv(cluster_file, sep=None, engine="python")
    if descriptor_column_name not in df_clusters.columns:
        raise ValueError(f"Cluster file {cluster_file} must contain column '{descriptor_column_name}'.")
    if "Cluster" not in df_clusters.columns:
        raise ValueError(f"Cluster file {cluster_file} must contain column 'Cluster'.")
    cluster_map = df_clusters.groupby("Cluster")[descriptor_column_name].apply(list).to_dict()
    return cluster_map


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
# Correlation core
# --------------------------------------------------
def compute_correlations_for_matrix(
    df,
    binary_predictors,
    binary_meta_vars,
    spearman_meta_vars,
    label_predictor_type,
    scope,
    cluster_set,
):
    """
    df: DataFrame with predictors + meta variables.
    binary_predictors: list of column names (tags/keywords or clusters, 0/1).
    binary_meta_vars: list of meta var names for phi.
    spearman_meta_vars: list of meta var names for Spearman.
    label_predictor_type: 'Tag' / 'Keyword' / 'Cluster'
    scope: 'Only_Rules' or 'All_Guidelines'
    cluster_set: 'All' or 'Min2'
    """
    phi_rows = []
    spear_rows = []

    # Phi for binary meta
    for outcome in binary_meta_vars:
        if outcome not in df.columns:
            continue
        y = df[outcome].astype(int).values
        for pred in binary_predictors:
            x = df[pred].astype(int).values
            corr, pval = phi_correlation(x, y)
            phi_rows.append(
                {
                    "Scope": scope,
                    "ClusterSet": cluster_set,
                    "Outcome": outcome,
                    label_predictor_type: pred,
                    "Correlation": corr,
                    "P_value": pval,
                }
            )

    # Spearman for ordinal/numeric meta
    for outcome in spearman_meta_vars:
        if outcome not in df.columns:
            continue
        y = df[outcome].astype(float).values
        for pred in binary_predictors:
            x = df[pred].astype(int).values
            corr, pval = spearman_correlation(x, y)
            spear_rows.append(
                {
                    "Scope": scope,
                    "ClusterSet": cluster_set,
                    "Outcome": outcome,
                    label_predictor_type: pred,
                    "Correlation": corr,
                    "P_value": pval,
                }
            )

    return phi_rows, spear_rows


# --------------------------------------------------
# GENERIC RUNNER FOR TAGS / KEYWORDS
# --------------------------------------------------
def run_descriptor_for(kind, scope, cluster_set, meta_all):
    """
    kind: 'Tags' or 'Keywords'
    scope: 'Only_Rules' or 'All_Guidelines'
    cluster_set: 'All' or 'Min2'
    meta_all: metavariables dataframe
    """
    print(f"\n=== {kind.upper()} — {scope} / {cluster_set} ===")

    # --- Resolve paths and labels based on kind + scope ---
    if kind == "P1":
        if scope == "Only_Rules":
            descriptor_file = P1_TAGS_ONLY_RULES_FILE
        else:
            descriptor_file = P1_TAGS_ALL_GUIDELINES_FILE

        cluster_file = P1_CLUSTER_FILES[(scope, cluster_set)]
        descriptor_label = "Phase 1"
        output_dir = OUTPUT_P1_DIR
        out_prefix = "Correlation_Results_P1"

    else:  # kind == "P2"
        if scope == "Only_Rules":
            descriptor_file = P2_TAGS_ONLY_RULES_FILE
        else:
            descriptor_file = P2_TAGS_ALL_GUIDELINES_FILE

        cluster_file = P2_CLUSTER_FILES[(scope, cluster_set)]
        descriptor_label = "Phase 2"
        output_dir = OUTPUT_P2_DIR
        out_prefix = "Correlation_Results_P2"

    # --- Merge descriptors with metavariables ---
    df_merged, rule_col = merge_descriptors_with_meta(descriptor_file, meta_all)

    # Descriptor columns = all after rule_col, before meta columns
    n_meta_cols = meta_all.shape[1] - 1  # exclude rule column
    n_total_cols = df_merged.shape[1]
    n_desc_cols = n_total_cols - 1 - n_meta_cols
    desc_cols = df_merged.columns[1 : 1 + n_desc_cols]

    # Ensure 0/1
    df_merged[desc_cols] = df_merged[desc_cols].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0).astype(int)

    # Decide which meta variables to use
    if scope == "Only_Rules":
        binary_meta_vars = [m for m in BINARY_METAS   if m in df_merged.columns]
        spearman_meta_vars = [m for m in SPEARMAN_METAS if m in df_merged.columns]
    else:
        # All_Guidelines: only Tools listed + Program semantics needed, phi only
        binary_meta_vars = [m for m in ["Tools listed", "Program semantics needed"] if m in df_merged.columns]
        spearman_meta_vars = []

    # Containers for this combination
    desc_phi_all = []
    desc_spear_all = []
    cluster_phi_all = []
    cluster_spear_all = []

    # --- Descriptor-level correlations (tags or keywords) ---
    phi_rows, spear_rows = compute_correlations_for_matrix(
        df=df_merged,
        binary_predictors=list(desc_cols),
        binary_meta_vars=binary_meta_vars,
        spearman_meta_vars=spearman_meta_vars,
        label_predictor_type=descriptor_label,
        scope=scope,
        cluster_set=cluster_set,
    )
    desc_phi_all.extend(phi_rows)
    desc_spear_all.extend(spear_rows)

    # --- Cluster-level correlations ---
    cluster_map = load_cluster_map(cluster_file, descriptor_column_name=descriptor_label)
    df_clusters_binary = build_cluster_binary_matrix(df_merged, desc_cols, cluster_map)
    df_cluster = pd.concat([df_clusters_binary, df_merged], axis=1)

    phi_rows_c, spear_rows_c = compute_correlations_for_matrix(
        df=df_cluster,
        binary_predictors=list(df_clusters_binary.columns),
        binary_meta_vars=binary_meta_vars,
        spearman_meta_vars=spearman_meta_vars,
        label_predictor_type="Cluster",
        scope=scope,
        cluster_set=cluster_set,
    )
    cluster_phi_all.extend(phi_rows_c)
    cluster_spear_all.extend(spear_rows_c)

    # --- Build DataFrames and save to THIS combo's file ---
    df_desc_phi       = pd.DataFrame(desc_phi_all)
    df_desc_spear     = pd.DataFrame(desc_spear_all)
    df_cluster_phi    = pd.DataFrame(cluster_phi_all)
    df_cluster_spear  = pd.DataFrame(cluster_spear_all)

    if not df_desc_phi.empty:
        df_desc_phi.sort_values(
            ["Outcome", "Correlation"],
            ascending=[True, False],
            inplace=True,
        )
    if not df_desc_spear.empty:
        df_desc_spear.sort_values(
            ["Outcome", "Correlation"],
            ascending=[True, False],
            inplace=True,
        )
    if not df_cluster_phi.empty:
        df_cluster_phi.sort_values(
            ["Outcome", "Correlation"],
            ascending=[True, False],
            inplace=True,
        )
    if not df_cluster_spear.empty:
        df_cluster_spear.sort_values(
            ["Outcome", "Correlation"],
            ascending=[True, False],
            inplace=True,
        )

    out_name = f"{out_prefix}_{scope}_{cluster_set}.xlsx"
    out_path = os.path.join(output_dir, out_name)

    with pd.ExcelWriter(out_path) as writer:
        # Sheet names depend on kind
        if kind == "P1":
            desc_phi_sheet   = "Phase_1_Phi"
            desc_spear_sheet = "Phase_1_Spearman"
        else:
            desc_phi_sheet   = "Phase_2_Phi"
            desc_spear_sheet = "Phase_2_Spearman"
        df_desc_phi.to_excel(writer,      sheet_name=desc_phi_sheet,      index=False)
        df_desc_spear.to_excel(writer,    sheet_name=desc_spear_sheet,    index=False)
        df_cluster_phi.to_excel(writer,   sheet_name="Cluster_Phi",       index=False)
        df_cluster_spear.to_excel(writer, sheet_name="Cluster_Spearman",  index=False)

    print(f"✅ Saved {kind.lower()} correlation results for {scope} / {cluster_set} → {out_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------
if __name__ == "__main__":
    print("=== Phi & Spearman correlation analysis")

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

    print("\n✅ All P1 & P2 correlation runs completed.")