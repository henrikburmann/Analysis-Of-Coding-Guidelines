import os
import pandas as pd
import networkx as nx
from collections import Counter
from itertools import combinations
from community import community_louvain

# ----------------------------
# CONFIG
# ----------------------------

KEYWORDS_ALL_GUIDELINES_FILE = "../2. File Manipulation/Output/Keywords/Extracted_Keywords_All_Guidelines.csv"
KEYWORDS_ONLY_RULES_FILE     = "../2. File Manipulation/Output/Keywords/Extracted_Keywords_Only_Rules.csv"

KEYWORDS_CLUSTER_DIR = "Output/Clusters/Keywords"
os.makedirs(KEYWORDS_CLUSTER_DIR, exist_ok=True)

MIN_JACCARD = 0.05

def _get_keyword_columns(df):
    cols = [
        c
        for c in df.columns
        if c.lower().startswith("keyword") and "score" not in c.lower()
    ]
    if not cols and len(df.columns) >= 5:
        return df.columns[1:5]
    if not cols:
        raise ValueError("No keyword columns found.")
    return cols


def cluster_keywords(input_file: str, min_occ: int, is_rules: bool):
    scope = "Only_Rules" if is_rules else "All_Guidelines"
    freq_name = "Min2" if min_occ >= 2 else "All"

    output_filename = f"Clusters_Keywords_{scope}_{freq_name}.csv"
    output_path = os.path.join(KEYWORDS_CLUSTER_DIR, output_filename)

    print(f"\n🔹 Processing: {output_filename}")
    print(f"   Input = {input_file}")

    df = pd.read_csv(input_file, sep=None, engine="python")
    keyword_cols = _get_keyword_columns(df)

    freq = Counter()
    coocc = Counter()

    for _, row in df[keyword_cols].iterrows():
        kws = {
            str(v).strip().lower()
            for v in row.values
            if isinstance(v, str) and v.strip().lower() != "nan" and v.strip() != ""
        }
        for kw in kws:
            freq[kw] += 1
        for a, b in combinations(sorted(kws), 2):
            coocc[(a, b)] += 1

    kept = {kw for kw, c in freq.items() if c >= min_occ}
    print(f"Kept {len(kept)} keywords (min_occ = {min_occ}).")

    if not kept:
        print("⚠️ No keywords meet the threshold.")
        return

    # Build graph
    G = nx.Graph()
    G.add_nodes_from(kept)

    for (a, b), co in coocc.items():
        if a in kept and b in kept:
            union = freq[a] + freq[b] - co
            if union > 0:
                jacc = co / union
                if jacc >= MIN_JACCARD:
                    G.add_edge(a, b, weight=float(jacc))

    if G.number_of_nodes() == 0:
        print("⚠️ Graph has no nodes.")
        return

    # Louvain
    part = community_louvain.best_partition(G, weight="weight", random_state=42)
    df_clusters = pd.DataFrame(part.items(), columns=["Keyword", "Cluster"]).sort_values("Cluster")

    df_clusters.to_csv(output_path, index=False)
    print(f"✅ Saved clusters → {output_path}")


if __name__ == "__main__":
    cluster_keywords(KEYWORDS_ALL_GUIDELINES_FILE, min_occ=1, is_rules=False)
    cluster_keywords(KEYWORDS_ALL_GUIDELINES_FILE, min_occ=2, is_rules=False)

    cluster_keywords(KEYWORDS_ONLY_RULES_FILE,   min_occ=1, is_rules=True)
    cluster_keywords(KEYWORDS_ONLY_RULES_FILE,   min_occ=2, is_rules=True)

    print("\n📌 Keyword clustering complete.")
