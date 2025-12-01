import pandas as pd
import numpy as np
import os

# ----------------------------
# CONFIG
# ----------------------------
TAGS_FILE = "Tags_rules_binary.csv"  # cleaned binary tag matrix
CLUSTERS_FILE = "Results/Graph_Louvain_Jaccard/TagClusters_Louvain_Jaccard.xlsx"
OUTPUT_DIR = "Results/MetaCorrelation_Analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv(TAGS_FILE, dtype=str).fillna("0")
df.iloc[:, 1:] = df.iloc[:, 1:].replace({"True": 1, "False": 0, "": 0}).astype(int)

rule_col = df.columns[0]
meta_cols = df.columns[1:4]
tag_cols = df.columns[4:]

clusters = pd.read_excel(CLUSTERS_FILE)
clusters = clusters.rename(columns={clusters.columns[0]: "Tag", clusters.columns[1]: "Cluster"})

print(f"Loaded {len(df)} rules and {len(tag_cols)} tags.")
print(f"Loaded {clusters['Cluster'].nunique()} clusters from {os.path.basename(CLUSTERS_FILE)}.")

# ----------------------------
# 1. TAG-LEVEL META RATES
# ----------------------------
tag_meta_records = [] 

#Iterates over the tag cols to find all the rules where the tag is present in. 
#Then computes the mean of the meta columns for those rules.
for tag in tag_cols:
    mask = df[tag] == 1
    if mask.sum() == 0:
        continue
    subset = df.loc[mask, meta_cols].mean()
    tag_meta_records.append({
        "Tag": tag,
        "Occurrences": int(mask.sum()),
        "Not detectable rate": round(subset[meta_cols[0]], 3),
        "Tools listed rate": round(subset[meta_cols[1]], 3),
        "Program semantics rate": round(subset[meta_cols[2]], 3)
    })
    tag_meta_df = pd.DataFrame(tag_meta_records)

# TAG-META CORRELATION. Uses Pearson correlation to find associations between each tag and each meta column.
# Get a Phi value for each tag-meta pair. > 0 means positive association, < 0 means negative association.
corr_records = [] # List to hold correlation dataframes
for meta in meta_cols:
    corr = df[tag_cols].corrwith(df[meta])
    temp = pd.DataFrame({
        "Tag": corr.index,
        f"Correlation with {meta}": corr.values
    })
    corr_records.append(temp.set_index("Tag"))

corr_df = pd.concat(corr_records, axis=1).reset_index()

# Merge correlation + rate info
tag_summary = pd.merge(tag_meta_df, corr_df, on="Tag", how="left")
tag_summary.to_excel(os.path.join(OUTPUT_DIR, "TagLevel_Meta_Associations.xlsx"), index=False)













# ----------------------------
# 3. CLUSTER-LEVEL META PROFILES
# ----------------------------
cluster_summary = []

for cid in sorted(clusters["Cluster"].unique()):
    tags_in_cluster = clusters.loc[clusters["Cluster"] == cid, "Tag"].tolist()
    valid_tags = [t for t in tags_in_cluster if t in tag_cols]
    if not valid_tags:
        continue

    rule_mask = df[valid_tags].any(axis=1)
    n_rules = rule_mask.sum()
    subset_meta = df.loc[rule_mask, meta_cols].mean()

    cluster_summary.append({
        "Cluster": cid,
        "Tags in cluster": len(valid_tags),
        "Rules covered": int(n_rules),
        "Not detectable rate": round(subset_meta[meta_cols[0]], 3),
        "Tools listed rate": round(subset_meta[meta_cols[1]], 3),
        "Program semantics rate": round(subset_meta[meta_cols[2]], 3)
    })

cluster_df = pd.DataFrame(cluster_summary)
cluster_df.to_excel(os.path.join(OUTPUT_DIR, "ClusterLevel_Meta_Associations.xlsx"), index=False)
print(f"✅ Saved cluster-level meta profiles for {len(cluster_df)} clusters.")

# ----------------------------
# 4. CLUSTER META CORRELATIONS
# ----------------------------
# Compute correlations between cluster-level meta values
meta_corr = cluster_df[
    ["Not detectable rate", "Tools listed rate", "Program semantics rate"]
].corr()

meta_corr.to_excel(os.path.join(OUTPUT_DIR, "ClusterLevel_Meta_CorrelationMatrix.xlsx"))
print("✅ Saved meta correlation matrix for clusters.")

# # ----------------------------
# # 5. SUMMARY OUTPUT
# # ----------------------------
# print("\n🎯 Analysis complete. Files written to:")
# print(f" - Tag-level associations → {OUTPUT_DIR}/TagLevel_Meta_Associations.xlsx")
# print(f" - Cluster-level profiles → {OUTPUT_DIR}/ClusterLevel_Meta_Associations.xlsx")
# print(f" - Cluster-level correlation matrix → {OUTPUT_DIR}/ClusterLevel_Meta_CorrelationMatrix.xlsx")

# # ----------------------------
# # 6. ADVANCED ASSOCIATION ANALYSIS
# # ----------------------------
# from scipy.stats import chi2_contingency
# import math

# def cramers_v(chi2, n, r, k):
#     """Compute Cramér’s V given chi-square, n samples, r rows, k cols"""
#     return math.sqrt((chi2 / n) / (min(k - 1, r - 1)))

# adv_results = []

# for meta in meta_cols:
#     y = df[meta].astype(int)
#     for tag in tag_cols:
#         x = df[tag].astype(int)
#         contingency = pd.crosstab(x, y)
#         if contingency.shape == (2, 2):  # valid 2x2 table
#             chi2, p, dof, _ = chi2_contingency(contingency)
#             n = contingency.values.sum()
#             v = cramers_v(chi2, n, 2, 2)
#             adv_results.append({
#                 "Tag": tag,
#                 "Meta": meta,
#                 "CramersV": round(v, 3),
#                 "p_value": round(p, 6)
#             })

# adv_df = pd.DataFrame(adv_results)
# adv_df.to_excel(os.path.join(OUTPUT_DIR, "Advanced_Tag_Meta_Association.xlsx"), index=False)
# print(f"✅ Saved chi-square & Cramér’s V associations for {len(adv_df)} tag–meta pairs.")

# from sklearn.linear_model import LogisticRegression
# from sklearn.preprocessing import StandardScaler

# logit_summary = []

# for meta in meta_cols:
#     y = df[meta].astype(int)
#     X = df[tag_cols].astype(int)
#     if y.sum() == 0 or y.sum() == len(y):
#         continue  # skip constant columns
#     model = LogisticRegression(max_iter=1000, penalty='l2')
#     model.fit(X, y)
#     coefs = pd.Series(model.coef_[0], index=tag_cols)
#     top_tags = coefs.abs().sort_values(ascending=False)
#     for tag, weight in top_tags.items():
#         logit_summary.append({
#             "Meta": meta,
#             "Tag": tag,
#             "Coefficient": round(float(coefs[tag]), 4),
#             "Abs_Coeff": round(float(abs(weight)), 4)
#         })

# logit_df = pd.DataFrame(logit_summary).sort_values(["Meta", "Abs_Coeff"], ascending=[True, False])
# logit_df.to_excel(os.path.join(OUTPUT_DIR, "LogisticRegression_TagPredictors.xlsx"), index=False)
# print("✅ Saved logistic regression predictors for each meta variable.")
