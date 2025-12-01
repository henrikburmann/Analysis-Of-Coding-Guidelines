import pandas as pd
import numpy as np
import os
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# CONFIG
# -----------------------------
INPUT_FILE = "It2_Tags.csv"
pathname = "Results/Combined"  

# Create output directory if missing
os.makedirs(pathname, exist_ok=True)

# -----------------------------
# 1) Load & clean
# -----------------------------
df = pd.read_csv(INPUT_FILE, dtype={'Rule code': str})
df = df.fillna("False")

# Columns
rule_col = df.columns[0]       # A
meta_cols = df.columns[1:4]    # B–D
tag_cols = df.columns[4:]      # E→end

def to_bool(val) -> bool:
    if pd.isna(val):
        return False
    s = str(val).strip().lower()
    return s in ("true", "True", "TRUE", "1", "yes", "y")

meta_df = df[meta_cols].applymap(to_bool)
meta_df.columns = ["Not detectable", "Tools listed", "Program semantics needed"]
tags_bin = df[tag_cols].applymap(to_bool)

rule_codes = df[rule_col]
print(f"Loaded {len(rule_codes)} rules and {tags_bin.shape[1]} tags.")

# -----------------------------
# 2) Build tags × rules
# -----------------------------
tags_by_rules = tags_bin.T
tags_by_rules.index.name = "Tag"
row_var = tags_by_rules.var(axis=1)
tags_filt = tags_by_rules.loc[row_var > 0]
tag_names = tags_filt.index.to_numpy()
print(f"Using {len(tag_names)} tags (removed {(row_var == 0).sum()} constant tags).")

# -----------------------------
# 3) Normalize (spherical K-means)
# -----------------------------
X = tags_filt.to_numpy(dtype=float)
row_norms = np.linalg.norm(X, axis=1, keepdims=True)
row_norms[row_norms == 0] = 1.0
X_norm = X / row_norms

# -----------------------------
# 4) Optimal K (cosine silhouette)
# -----------------------------
def best_k_via_silhouette(Xn, min_k=2, max_k=15):
    n_samples = Xn.shape[0]
    if n_samples <= 2:
        return 1, None
    max_k = min(max_k, n_samples - 1)
    best_k, best_score = None, -1.0
    for k in range(min_k, max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(Xn)
        if np.unique(labels).size < 2:
            continue
        score = silhouette_score(Xn, labels, metric="cosine")
        print(f"Silhouette (cosine) for k={k}: {score:.3f}")
        if score > best_score:
            best_k, best_score = k, score
    if best_k is None:
        best_k = 1
    return best_k, best_score

best_k, best_score = best_k_via_silhouette(X_norm, 2, 12)
if best_k == 1:
    print("\nNo clear separation, using K=1.")
else:
    print(f"\n✅ Suggested K={best_k} (silhouette={best_score:.3f})")

# -----------------------------
# 5) Final clustering
# -----------------------------
km = KMeans(n_clusters=best_k, random_state=42, n_init=20)
clusters = km.fit_predict(X_norm)
df_tags = pd.DataFrame({"Tag": tag_names, "Cluster": clusters}).sort_values("Cluster")

# -----------------------------
# 6) Cosine pairs >0.4
# -----------------------------
cos_sim = cosine_similarity(X_norm)
np.fill_diagonal(cos_sim, 0.0)
pairs = [
    (tag_names[i], tag_names[j], round(float(cos_sim[i, j]), 2))
    for i in range(len(tag_names)) for j in range(i+1, len(tag_names))
    if cos_sim[i, j] > 0.4
]
pd.DataFrame(pairs, columns=["TagA", "TagB", "Cosine"]).to_excel(
    os.path.join(pathname, "TagCosinePairs.xlsx"), index=False
)
print(f"Saved {len(pairs)} cosine pairs (>0.4) to {pathname}/TagCosinePairs.xlsx")

# -----------------------------
# 7) Directional dependencies (>0.8)
# -----------------------------
tag_rule = tags_filt.to_numpy(dtype=int)
tag_totals = tag_rule.sum(axis=1)
dep_pairs = []
threshold = 0.8
for i in range(len(tag_names)):
    for j in range(len(tag_names)):
        if i == j: continue
        both = np.sum((tag_rule[i] == 1) & (tag_rule[j] == 1))
        if tag_totals[i] > 0:
            dep = both / tag_totals[i]
            if dep >= threshold:
                dep_pairs.append((tag_names[i], tag_names[j], round(dep, 2)))

pd.DataFrame(dep_pairs, columns=["TagA", "DependsOnB", "Dependency"]).to_excel(
    os.path.join(pathname, "TagDependencies.xlsx"), index=False
)
print(f"Saved {len(dep_pairs)} directional dependencies (>0.8) to {pathname}/TagDependencies.xlsx")

# -----------------------------
# 8) Meta probabilities for B/C/D per cluster
# -----------------------------
meta_summary = []
for k in range(best_k):
    tags_in_cluster = df_tags[df_tags.Cluster == k]["Tag"].tolist()
    rule_mask = tags_bin[tags_in_cluster].any(axis=1)
    n_rules = rule_mask.sum()
    if n_rules == 0:
        probs = {m: 0.0 for m in meta_df.columns}
    else:
        subset_meta = meta_df.loc[rule_mask]
        probs = {m: round(subset_meta[m].mean(), 3) for m in meta_df.columns}
    meta_summary.append({"Cluster": k+1, "RulesCovered": int(n_rules), **probs})

pd.DataFrame(meta_summary).to_excel(
    os.path.join(pathname, "ClusterMetaProbabilities.xlsx"), index=False
)
print(f"✅ Saved cluster-level probabilities for B, C, D to {pathname}/ClusterMetaProbabilities.xlsx")

# -----------------------------
# 9) Save list of tags per cluster
# -----------------------------
freq = tags_filt.sum(axis=1)
df_clusters = (
    pd.DataFrame({
        "Tag": tag_names,
        "Cluster": clusters,
        "Occurences": [freq[t] for t in tag_names]
    })
    .sort_values(["Cluster", "Tag"])
)

cluster_tables = []
max_len = 0
for k in range(best_k):
    group = df_clusters[df_clusters["Cluster"] == k][["Tag", "Occurences"]].reset_index(drop=True)
    cluster_tables.append(group)
    max_len = max(max_len, len(group))

for i in range(len(cluster_tables)):
    extra = max_len - len(cluster_tables[i])
    if extra > 0:
        pad = pd.DataFrame({"Tag": [""]*extra, "Occurences": [""]*extra})
        cluster_tables[i] = pd.concat([cluster_tables[i], pad], ignore_index=True)

wide = pd.concat(cluster_tables, axis=1)
cols = []
for k in range(best_k):
    cols += [f"Cluster {k+1}", f"Occurences {k+1}"]
wide.columns = cols

wide.to_excel(os.path.join(pathname, "TagClusters.xlsx"), index=False)
print(f"✅ Saved cluster composition to {pathname}/TagClusters.xlsx")
