import pandas as pd
import numpy as np
import os
from scipy.stats import chi2_contingency

# --------------------------------------------------
# Phi Coefficient Function
# --------------------------------------------------
def phi_correlation(x, y):
    """Compute phi coefficient (φ) and p-value using a chi-square test."""
    a = np.sum((x == 1) & (y == 1))
    b = np.sum((x == 1) & (y == 0))
    c = np.sum((x == 0) & (y == 1))
    d = np.sum((x == 0) & (y == 0))

    table = np.array([[a, b], [c, d]])

    # Handle degenerate cases
    if np.any(table.sum(axis=0) == 0) or np.any(table.sum(axis=1) == 0):
        return np.nan, np.nan

    chi2, p, _, _ = chi2_contingency(table, correction=False)
    n = table.sum()
    phi = np.sqrt(chi2 / n)

    # Direction (sign)
    odds_ratio = (a * d) / (b * c) if b * c != 0 else np.inf
    if odds_ratio < 1:
        phi = -phi

    return phi, p


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
INPUT_FILE = "../../Input_files/Merged_Keywords_with_Meta_Only_Rules.xlsx"
CLUSTERS_FILE = "../../Results/Only_Rules/Clustering/Keyword_Cooccurrence_Louvain_Jaccard_Remove_Single/KeywordClusters_Louvain_Jaccard_Remove_Single.xlsx"
OUTPUT_DIR = "../../Results/Only_Rules/Analysis/Phi_Correlation/Keywords_Remove_Single"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
df = pd.read_excel(INPUT_FILE)
rule_col = df.columns[0]
meta_cols = df.columns[1:4]
keyword_cols = df.columns[4:]

print(f"Loaded {len(df)} rules and {len(keyword_cols)} keyword columns.")

# Extract keyword lists per rule
df["keywords"] = df[keyword_cols].astype(str).apply(
    lambda row: [w.strip().lower() for w in row if isinstance(w, str) and w.strip().lower() not in ["", "nan"]],
    axis=1
)

# Build set of all unique keywords
all_keywords = sorted({kw for kws in df["keywords"] for kw in kws})
print(f"Found {len(all_keywords)} unique keywords.")

# --------------------------------------------------
# BUILD RULE × KEYWORD BINARY MATRIX
# --------------------------------------------------
kw_matrix = pd.DataFrame(0, index=df.index, columns=all_keywords)
for i, kws in enumerate(df["keywords"]):
    kw_matrix.loc[i, kws] = 1

df_bin = pd.concat([df[meta_cols], kw_matrix], axis=1)

# --------------------------------------------------
# LOAD CLUSTERS
# --------------------------------------------------
df_clusters = pd.read_excel(CLUSTERS_FILE)
print(f"Loaded {len(df_clusters)} keywords across {df_clusters['Cluster'].nunique()} clusters.")

# --------------------------------------------------
# PHI CORRELATION — INDIVIDUAL KEYWORDS
# --------------------------------------------------
results_keywords = []
for outcome in meta_cols:
    for kw in all_keywords:
        corr, pval = phi_correlation(df_bin[kw].values, df_bin[outcome].values)
        results_keywords.append({
            "Outcome": outcome,
            "Keyword": kw,
            "Phi": corr,
            "P_value": pval
        })

df_kw_corr = pd.DataFrame(results_keywords)
df_kw_corr.sort_values(["Outcome", "Phi"], ascending=[True, False], inplace=True)
print("✅ Computed keyword-level correlations.")

# --------------------------------------------------
# PHI CORRELATION — CLUSTERS
# --------------------------------------------------
cluster_map = df_clusters.groupby("Cluster")["Keyword"].apply(list).to_dict()

df_clusters_binary = pd.DataFrame(index=df.index)
for cluster_id, kws in cluster_map.items():
    colname = f"Cluster_{cluster_id}"
    df_clusters_binary[colname] = (df_bin[kws].sum(axis=1) > 0).astype(int)

results_clusters = []
for outcome in meta_cols:
    for cluster_col in df_clusters_binary.columns:
        corr, pval = phi_correlation(df_clusters_binary[cluster_col].values, df_bin[outcome].values)
        results_clusters.append({
            "Outcome": outcome,
            "Cluster": cluster_col,
            "Phi": corr,
            "P_value": pval
        })

df_cluster_corr = pd.DataFrame(results_clusters)
df_cluster_corr.sort_values(["Outcome", "Phi"], ascending=[True, False], inplace=True)
print("✅ Computed cluster-level correlations.")

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------
out_path = os.path.join(OUTPUT_DIR, "Phi_Correlation_Keywords.xlsx")
with pd.ExcelWriter(out_path) as writer:
    df_kw_corr.to_excel(writer, sheet_name="Keyword_Level", index=False)
    df_cluster_corr.to_excel(writer, sheet_name="Cluster_Level", index=False)

print(f"✅ Results saved to: {out_path}")
