import pandas as pd
import numpy as np
import os

from scipy.stats import chi2_contingency
import numpy as np

def phi_correlation(x, y):
    """
    Compute the phi coefficient (φ) and p-value via chi-square test
    for two binary arrays of equal length.
    """
    # Contingency table
    a = np.sum((x == 1) & (y == 1))
    b = np.sum((x == 1) & (y == 0))
    c = np.sum((x == 0) & (y == 1))
    d = np.sum((x == 0) & (y == 0))
    
    table = np.array([[a, b],
                      [c, d]])
    
    # Handle degenerate cases (no variance)
    if np.any(table.sum(axis=0) == 0) or np.any(table.sum(axis=1) == 0):
        return np.nan, np.nan
    
    # Chi-square test
    chi2, p, _, _ = chi2_contingency(table, correction=False)
    
    # Phi coefficient
    n = table.sum()
    phi = np.sqrt(chi2 / n)
    
    # Determine direction (same as Pearson’s sign)
    # Positive if odds ratio > 1, negative if < 1
    odds_ratio = (a * d) / (b * c) if b * c != 0 else np.inf
    if odds_ratio < 1:
        phi = -phi
    
    return phi, p


# ----------------------------
# CONFIG
# ----------------------------
INPUT_FILE = "../../Input_files/Tags_rules_binary.csv"
CLUSTERS_FILE = "../../Results/Only_Rules/Clustering/Tags_Louvain_Jaccard_Without_Single_Tags/TagClusters_Louvain_Jaccard.xlsx"
OUTPUT_DIR = "../../Results/Only_Rules/Analysis/Phi_Correlation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv(INPUT_FILE)
rule_col = df.columns[0]
meta_cols = df.columns[1:4]   # ["Not detectable", "Tools listed", "Program semantic needed"]
tag_cols = df.columns[4:]

print(f"Loaded {len(df)} rules and {len(tag_cols)} tag columns.")

# ensure boolean/binary numeric columns
cols_to_convert = list(meta_cols) + list(tag_cols)
df[cols_to_convert] = df[cols_to_convert].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

# ----------------------------
# LOAD CLUSTERS
# ----------------------------
df_clusters = pd.read_excel(CLUSTERS_FILE)
print(f"Loaded {len(df_clusters)} tags assigned to {df_clusters['Cluster'].nunique()} clusters.")

# ----------------------------
# Phi CORRELATION FOR TAGS
# ----------------------------
results_tags = []

for outcome in meta_cols:
    for tag in tag_cols:
        try:
            corr, pval = phi_correlation(df[tag].values, df[outcome].values)
            results_tags.append({
                "Outcome": outcome,
                "Tag": tag,
                "Correlation": corr,
                "P_value": pval
            })
        except Exception:
            results_tags.append({
                "Outcome": outcome,
                "Tag": tag,
                "Correlation": np.nan,
                "P_value": np.nan
            })

df_tag_corr = pd.DataFrame(results_tags)
df_tag_corr.sort_values(["Outcome", "Correlation"], ascending=[True, False], inplace=True)
print("✅ Computed   tag-level correlations.")

# ----------------------------
# AGGREGATE TAGS BY CLUSTER
# ----------------------------
# Create cluster-to-tags mapping
cluster_map = df_clusters.groupby("Cluster")["Tag"].apply(list).to_dict()

# For each cluster, create a binary column (1 if rule has any tag from that cluster)
df_clusters_binary = pd.DataFrame(index=df.index)
for cluster_id, tags in cluster_map.items():
    cluster_col = f"Cluster_{cluster_id}"
    df_clusters_binary[cluster_col] = (df[tags].sum(axis=1) > 0).astype(int)

# ----------------------------
# Phi Correlation FOR CLUSTERS
# ----------------------------
results_clusters = []

for outcome in meta_cols:
    for cluster_col in df_clusters_binary.columns:
        try:
            corr, pval = phi_correlation(df_clusters_binary[cluster_col].values, df[outcome].values)
            results_clusters.append({
                "Outcome": outcome,
                "Cluster": cluster_col,
                "Correlation": corr,
                "P_value": pval
            })
        except Exception:
            results_clusters.append({
                "Outcome": outcome,
                "Cluster": cluster_col,
                "Correlation": np.nan,
                "P_value": np.nan
            })

df_cluster_corr = pd.DataFrame(results_clusters)
df_cluster_corr.sort_values(["Outcome", "Correlation"], ascending=[True, False], inplace=True)
print("✅ Computed cluster-level correlations.")

# ----------------------------
# SAVE RESULTS
# ----------------------------
with pd.ExcelWriter(os.path.join(OUTPUT_DIR, "Phi_correlation_Results_Without_Single_Tags.xlsx")) as writer:
    df_tag_corr.to_excel(writer, sheet_name="Tag_Level", index=False)
    df_cluster_corr.to_excel(writer, sheet_name="Cluster_Level", index=False)

print(f"✅ Results saved to {os.path.join(OUTPUT_DIR, 'Phi_correlation_Results_Without_Single_Tags.xlsx')}")