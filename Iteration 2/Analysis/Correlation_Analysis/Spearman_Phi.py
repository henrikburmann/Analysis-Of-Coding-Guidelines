import pandas as pd
import numpy as np
import os

from scipy.stats import chi2_contingency, spearmanr

IS_ONLY_RULES = True   # Set to True to process only rules
IS_WITHOUT_SINGLES = True  # Set to True to remove non-frequent tags

# --------------------------------------------------
# Phi Coefficient for two binary variables
# --------------------------------------------------
def phi_correlation(x, y):
    """
    Compute the phi coefficient (φ) and p-value via chi-square test
    for two binary arrays of equal length.
    x, y: 1D numpy arrays of 0/1 values
    """
    a = np.sum((x == 1) & (y == 1))
    b = np.sum((x == 1) & (y == 0))
    c = np.sum((x == 0) & (y == 1))
    d = np.sum((x == 0) & (y == 0))

    table = np.array([[a, b],
                      [c, d]])

    # Degenerate cases: no variation in rows or columns
    if np.any(table.sum(axis=0) == 0) or np.any(table.sum(axis=1) == 0):
        return np.nan, np.nan

    chi2, p, _, _ = chi2_contingency(table, correction=False)
    n = table.sum()
    phi = np.sqrt(chi2 / n)

    # Sign based on odds ratio
    odds_ratio = (a * d) / (b * c) if b * c != 0 else np.inf
    if odds_ratio < 1:
        phi = -phi

    return phi, p


# --------------------------------------------------
# Spearman Rank Correlation for binary vs ordinal/numeric
# --------------------------------------------------
def spearman_correlation(x, y):
    """
    Compute Spearman rank correlation and p-value.
    x: binary array (0/1) or any numeric
    y: ordinal/numeric meta variable (e.g., 1–3, 1–27)
    """
    if np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan, np.nan

    rho, p = spearmanr(x, y)
    return rho, p


# --------------------------------------------------
# CONFIG: paths depend on IS_ONLY_RULES / IS_WITHOUT_SINGLES
# --------------------------------------------------
if IS_ONLY_RULES:
    INPUT_FILE = "../../Input_files/Tags_rules_binary.csv"
    OUTPUT_DIR = "../../Results/Rules/Analysis/Phi_Spearman_Correlation"
    if IS_WITHOUT_SINGLES:
        CLUSTERS_FILE = "../../Results/Rules/Clustering/Jaccard_Louvain_Remove_Nonfrequent_Tags.xlsx"
    else:
        CLUSTERS_FILE = "../../Results/Rules/Clustering/Jaccard_Louvain_With_All_Tags.xlsx"
else:
    INPUT_FILE = "../../Input_files/Tags_all_guidelines_binary.csv"
    OUTPUT_DIR = "../../Results/Guidelines/Analysis/Phi_Spearman_Correlation"
    if IS_WITHOUT_SINGLES:
        CLUSTERS_FILE = "../../Results/Guidelines/Clustering/Jaccard_Louvain_Remove_Nonfrequent_Tags.xlsx"
    else:
        CLUSTERS_FILE = "../../Results/Guidelines/Clustering/Jaccard_Louvain_With_All_Tags.xlsx"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
df = pd.read_csv(INPUT_FILE)

if IS_ONLY_RULES:
    # Layout for rules:
    # 0: Rule code
    # 1: Severity (1–3)
    # 2: Likelihood (1–3)
    # 3: Detectable (binary)
    # 4: Repairable (binary)
    # 5: Priority (1–27)
    # 6: Priority Level (1–3)
    # 7: Tools listed (binary)
    # 8: Program semantics needed (binary)
    rule_col = df.columns[0]
    severity_col = df.columns[1]
    likelihood_col = df.columns[2]
    detectable_col = df.columns[3]
    repairable_col = df.columns[4]
    priority_col = df.columns[5]
    priority_level_col = df.columns[6]
    tools_col = df.columns[7]
    progsem_col = df.columns[8]

    tag_cols = df.columns[9:]

    # Group meta variables by type
    binary_meta = [detectable_col, repairable_col, tools_col, progsem_col]
    ordinal_meta = [severity_col, likelihood_col, priority_level_col]
    numeric_meta = [priority_col]  # treat as ordinal for Spearman

else:
    # Layout for ALL GUIDELINES file:
    # 0: Rule code
    # 1: Meta 1 (ordinal)
    # 2: Meta 2 (ordinal)
    # 3: Meta 3 (ordinal)
    # 4+: tags
    rule_col = df.columns[0]
    meta_cols = list(df.columns[1:4])  # three ordinal/non-binary metas
    tag_cols = df.columns[4:]

    # In this mode we only handle ordinal (non-binary) variables
    binary_meta = []          # none
    ordinal_meta = meta_cols  # all three
    numeric_meta = []         # none

print(f"Loaded {len(df)} records and {len(tag_cols)} tag columns (before filtering).")

# Ensure numeric types for meta + tags
cols_to_convert = binary_meta + ordinal_meta + numeric_meta + list(tag_cols)
df[cols_to_convert] = df[cols_to_convert].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

# --------------------------------------------------
# FILTER TAGS WITH < 2 OCCURRENCES (if IS_WITHOUT_SINGLES)
# --------------------------------------------------
if IS_WITHOUT_SINGLES:
    tag_counts = df[tag_cols].sum(axis=0)
    keep_tags = tag_counts[tag_counts >= 2].index
    removed_tags = [t for t in tag_cols if t not in keep_tags]
    tag_cols = keep_tags
    print(f"Tag filtering (IS_WITHOUT_SINGLES=True): kept {len(tag_cols)} tags, removed {len(removed_tags)} tags with < 2 occurrences.")

else:
    print("Tag filtering skipped (IS_WITHOUT_SINGLES=False).")

# --------------------------------------------------
# LOAD CLUSTERS
# --------------------------------------------------
df_clusters = pd.read_excel(CLUSTERS_FILE)
print(f"Loaded {len(df_clusters)} tags assigned to {df_clusters['Cluster'].nunique()} clusters.")

# --------------------------------------------------
# TAG-LEVEL CORRELATIONS
# --------------------------------------------------
tag_phi_results = []
tag_spear_results = []

# Phi for binary meta variables vs tags (only when binary_meta non-empty)
for outcome in binary_meta:
    for tag in tag_cols:
        corr, pval = phi_correlation(df[tag].values, df[outcome].values)
        tag_phi_results.append({
            "Outcome": outcome,
            "Tag": tag,
            "Correlation": corr,
            "P_value": pval
        })

# Spearman for ordinal/numeric meta variables vs tags
for outcome in (ordinal_meta + numeric_meta):
    for tag in tag_cols:
        corr, pval = spearman_correlation(df[tag].values, df[outcome].values)
        tag_spear_results.append({
            "Outcome": outcome,
            "Tag": tag,
            "Correlation": corr,
            "P_value": pval
        })

df_tag_phi = (
    pd.DataFrame(tag_phi_results)
    if tag_phi_results
    else pd.DataFrame(columns=["Outcome", "Tag", "Correlation", "P_value"])
)
df_tag_phi.sort_values(["Outcome", "Correlation"], ascending=[True, False], inplace=True, ignore_index=True)

df_tag_spear = pd.DataFrame(tag_spear_results)
df_tag_spear.sort_values(["Outcome", "Correlation"], ascending=[True, False], inplace=True, ignore_index=True)

print("✅ Computed tag-level correlations (phi for binary meta where applicable, Spearman for ordinal/numeric).")

# --------------------------------------------------
# AGGREGATE TAGS BY CLUSTER
# --------------------------------------------------
cluster_map = df_clusters.groupby("Cluster")["Tag"].apply(list).to_dict()

df_clusters_binary = pd.DataFrame(index=df.index)
for cluster_id, tags in cluster_map.items():
    cluster_col = f"Cluster_{cluster_id}"

    # Only use tags that survived the occurrence filter AND exist in df
    existing_tags = [t for t in tags if t in tag_cols]
    if not existing_tags:
        df_clusters_binary[cluster_col] = 0
    else:
        df_clusters_binary[cluster_col] = (df[existing_tags].sum(axis=1) > 0).astype(int)

# --------------------------------------------------
# CLUSTER-LEVEL CORRELATIONS
# --------------------------------------------------
cluster_phi_results = []
cluster_spear_results = []

# Phi: cluster presence vs binary meta variables
for outcome in binary_meta:
    for cluster_col in df_clusters_binary.columns:
        corr, pval = phi_correlation(df_clusters_binary[cluster_col].values, df[outcome].values)
        cluster_phi_results.append({
            "Outcome": outcome,
            "Cluster": cluster_col,
            "Correlation": corr,
            "P_value": pval
        })

# Spearman: cluster presence vs ordinal/numeric meta variables
for outcome in (ordinal_meta + numeric_meta):
    for cluster_col in df_clusters_binary.columns:
        corr, pval = spearman_correlation(df_clusters_binary[cluster_col].values, df[outcome].values)
        cluster_spear_results.append({
            "Outcome": outcome,
            "Cluster": cluster_col,
            "Correlation": corr,
            "P_value": pval
        })

df_cluster_phi = (
    pd.DataFrame(cluster_phi_results)
    if cluster_phi_results
    else pd.DataFrame(columns=["Outcome", "Cluster", "Correlation", "P_value"])
)
df_cluster_phi.sort_values(["Outcome", "Correlation"], ascending=[True, False], inplace=True, ignore_index=True)

df_cluster_spear = pd.DataFrame(cluster_spear_results)
df_cluster_spear.sort_values(["Outcome", "Correlation"], ascending=[True, False], inplace=True, ignore_index=True)

print("✅ Computed cluster-level correlations (phi for binary meta where applicable, Spearman for ordinal/numeric).")

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------
out_path = os.path.join(OUTPUT_DIR, "Correlation_Results_Tags_Clusters.xlsx")
with pd.ExcelWriter(out_path) as writer:
    df_tag_phi.to_excel(writer, sheet_name="Tag_Phi_BinaryMeta", index=False)
    df_tag_spear.to_excel(writer, sheet_name="Tag_Spearman_OrdinalMeta", index=False)
    df_cluster_phi.to_excel(writer, sheet_name="Cluster_Phi_BinaryMeta", index=False)
    df_cluster_spear.to_excel(writer, sheet_name="Cluster_Spearman_OrdinalMeta", index=False)

print(f"✅ Results saved to {out_path}")
