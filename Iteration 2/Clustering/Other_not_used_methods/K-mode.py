import pandas as pd
import numpy as np
import os
from kmodes.kmodes import KModes  # pip install kmodes

# ----------------------------
# CONFIGURATION
# ----------------------------
INPUT_FILE = "Tags_rules_binary.csv"  # input file (binary 0/1 data)
OUTPUT_DIR = "Results/KModes_Tags"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_TAG_OCCURRENCES = 3   # drop tags that appear in < 3 rules
MAX_K = 15                # maximum number of clusters to test for "best" K

# ----------------------------
# 1. LOAD DATA
# ----------------------------
df = pd.read_csv(INPUT_FILE, dtype=str)
rule_col = df.columns[0]
meta_cols = df.columns[1:4]
tag_cols = df.columns[4:]

# Convert tag values to 0/1
for c in tag_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

print(f"Loaded {len(df)} rules and {len(tag_cols)} tag columns.")

# ----------------------------
# 2. BUILD TAG × RULE MATRIX
# ----------------------------
tags_by_rules = df[tag_cols].T
tags_by_rules.index.name = "Tag"
X_full = tags_by_rules.to_numpy(dtype=int)
tag_names_full = tags_by_rules.index.to_numpy()

# Count how many rules each tag appears in
tag_freq = X_full.sum(axis=1)

# Filter rare tags
mask = tag_freq >= MIN_TAG_OCCURRENCES
X = X_full[mask]
tag_names = tag_names_full[mask]
tag_freq = tag_freq[mask]

print(f"Kept {len(tag_names)} tags (≥{MIN_TAG_OCCURRENCES} occurrences). "
      f"Removed {(~mask).sum()} rare tags.")

# ----------------------------
# 3. FIND OPTIMAL NUMBER OF CLUSTERS (cost-based)
# ----------------------------
def best_k_via_cost(X, min_k=2, max_k=MAX_K):
    best_k, best_cost = None, float('inf')
    for k in range(min_k, min(max_k, X.shape[0]) + 1):
        km = KModes(n_clusters=k, init="Huang", n_init=10, random_state=42)
        km.fit(X)
        print(f"K={k:2d}, cost={km.cost_:.0f}")
        if km.cost_ < best_cost:
            best_k, best_cost = k, km.cost_
    return best_k, best_cost

best_k, best_cost = best_k_via_cost(X, 2, MAX_K)
print(f"\n✅ Best K = {best_k} (cost={best_cost:.0f})")

# ----------------------------
# 4. FINAL K-MODES CLUSTERING
# ----------------------------
km = KModes(n_clusters=best_k, init="Huang", n_init=20, random_state=42)
clusters = km.fit_predict(X)

df_clusters = pd.DataFrame({
    "Tag": tag_names,
    "Cluster": clusters
}).sort_values("Cluster")

# ----------------------------
# 5. SAVE CLUSTER RESULTS
# ----------------------------
out_path = os.path.join(OUTPUT_DIR, "TagClusters_KModes.xlsx")
df_clusters.to_excel(out_path, index=False)
print(f"✅ Saved clusters to {out_path}")

# ----------------------------
# 6. CLUSTER SUMMARIES (representative tags)
# ----------------------------
cluster_summary = []
for k in sorted(df_clusters["Cluster"].unique()):
    tags_in_cluster = df_clusters[df_clusters["Cluster"] == k]["Tag"].tolist()
    # Determine centroid-like representatives (tags with most overlaps)
    sub_X = X[[np.where(tag_names == t)[0][0] for t in tags_in_cluster]]
    co_occurrence = np.dot(sub_X, sub_X.T)
    np.fill_diagonal(co_occurrence, 0)
    scores = co_occurrence.sum(axis=1)
    top_tags = [tags_in_cluster[i] for i in np.argsort(scores)[::-1][:5]]
    cluster_summary.append({
        "Cluster": k,
        "Tags": len(tags_in_cluster),
        "Top_Representative_Tags": ", ".join(top_tags)
    })

df_summary = pd.DataFrame(cluster_summary)
df_summary.to_excel(os.path.join(OUTPUT_DIR, "ClusterSummary_KModes.xlsx"), index=False)
print("✅ Summary saved to ClusterSummary_KModes.xlsx")

print("\nAll done ✅")
