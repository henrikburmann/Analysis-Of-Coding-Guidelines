import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

# -----------------------------
# Step 1. Load & clean
# -----------------------------
df = pd.read_csv("PerRuleTags.csv", dtype={'Rule code': str})
df = df.fillna("False")

rule_codes = df.iloc[:, 0]
tags_bin = df.iloc[:, 1:].astype(str).apply(
    lambda col: col.str.strip().str.lower().isin(["true", "1"]).astype(int),
    axis=0
)

print(f"Loaded {len(rule_codes)} rules and {tags_bin.shape[1]} tags.")

# -----------------------------
# Step 2. Tags × rules
# -----------------------------
tags_by_rules = tags_bin.T
tags_by_rules.index.name = "Tag"

row_var = tags_by_rules.var(axis=1)
tags_filt = tags_by_rules.loc[row_var > 0]
tag_names = tags_filt.index.to_numpy()
print(f"Using {len(tag_names)} tags (removed {(row_var == 0).sum()} constant tags).")

# -----------------------------
# Step 3. Normalize (spherical K-means)
# -----------------------------
X = tags_filt.to_numpy(dtype=float)
row_norms = np.linalg.norm(X, axis=1, keepdims=True)
row_norms[row_norms == 0] = 1.0
X_norm = X / row_norms

# -----------------------------
# Step 4. Choose best K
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
# Step 5. Final clustering
# -----------------------------
km = KMeans(n_clusters=best_k, random_state=42, n_init=20)
clusters = km.fit_predict(X_norm)

# Frequencies (number of rules each tag hits)
freq = tags_filt.sum(axis=1)

df_out = pd.DataFrame({
    "Tag": tag_names,
    "Cluster": clusters,
    "Frequency": [freq[t] for t in tag_names]
}).sort_values(["Cluster", "Tag"])

# -----------------------------
# Step 6. Save to Excel (wide format)
# -----------------------------
cluster_tables = []
max_len = 0
for k in range(best_k):
    group = df_out[df_out["Cluster"] == k][["Tag", "Frequency"]].reset_index(drop=True)
    cluster_tables.append(group)
    if len(group) > max_len:
        max_len = len(group)

# Pad shorter clusters with blanks
for i in range(len(cluster_tables)):
    extra = max_len - len(cluster_tables[i])
    if extra > 0:
        pad = pd.DataFrame({"Tag": [""]*extra, "Frequency": [""]*extra})
        cluster_tables[i] = pd.concat([cluster_tables[i], pad], ignore_index=True)

# Combine side by side
wide = pd.concat(cluster_tables, axis=1)

# Rename columns: Cluster 1, , Cluster 2, ...
new_cols = []
for k in range(best_k):
    new_cols += [f"Cluster {k+1}", f"Freq {k+1}"]
wide.columns = new_cols

# Save as Excel
wide.to_excel("TagClusters.xlsx", index=False)
print("\n✅ Tag clusters saved to TagClusters.xlsx")

from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Step 7. Cosine similarities (>0.4)
# -----------------------------
X = tags_filt.to_numpy(dtype=float)
row_norms = np.linalg.norm(X, axis=1, keepdims=True)
row_norms[row_norms == 0] = 1.0
X_norm = X / row_norms

cos_sim = cosine_similarity(X_norm)
np.fill_diagonal(cos_sim, 0.0)

pairs = []
n = len(tag_names)
for i in range(n):
    for j in range(i+1, n):
        if cos_sim[i, j] > 0.4:
            pairs.append((tag_names[i], tag_names[j], round(float(cos_sim[i, j]), 2)))

cos_df = pd.DataFrame(pairs, columns=["TagA", "TagB", "Cosine"])
cos_df.to_excel("TagCosinePairs.xlsx", index=False)
print(f"\n✅ Saved cosine pairs (>0.4) to TagCosinePairs.xlsx with {len(cos_df)} rows")

# -----------------------------
# Step 8. Asymmetric dependencies
# -----------------------------
tag_rule = tags_filt.to_numpy(dtype=int)  # tags × rules
tag_totals = tag_rule.sum(axis=1)

dependency_pairs = []
threshold = 0.6  # can adjust

for i in range(n):
    for j in range(n):
        if i == j: 
            continue
        both = np.sum((tag_rule[i] == 1) & (tag_rule[j] == 1))
        if tag_totals[i] > 0:
            dep = both / tag_totals[i]
            if dep >= threshold:
                dependency_pairs.append((tag_names[i], tag_names[j], round(dep, 2)))

dep_df = pd.DataFrame(dependency_pairs, columns=["TagA", "DependsOnB", "Dependency"])
dep_df.to_excel("TagDependencies.xlsx", index=False)
print(f"✅ Saved asymmetric dependencies (>{threshold}) to TagDependencies.xlsx with {len(dep_df)} rows")
