import pandas as pd
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ----------------------------
# CONFIGURATION
# ----------------------------
CLUSTER_DIR = "../Output/Clusters"
DATA_DIR = "../../2. File Manipulation/Output"
TAG = "Tags"
KEYWORD = "Keywords"

# Base output dir for all cluster wordclouds
OUTPUT_DIR = "../Output/Visualization/WordClouds"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Subdirs for clusters and data
TAGS_CLUSTER_DIR = os.path.join(CLUSTER_DIR, TAG)
KEYWORDS_CLUSTER_DIR = os.path.join(CLUSTER_DIR, KEYWORD)

TAGS_DATA_DIR = os.path.join(DATA_DIR, TAG)
KEYWORDS_DATA_DIR = os.path.join(DATA_DIR, KEYWORD)

# Expected data filenames
TAG_DATA_FILES = {
    "All_Guidelines": os.path.join(TAGS_DATA_DIR, "Extracted_Tags_All_Guidelines.csv"),
    "Only_Rules":     os.path.join(TAGS_DATA_DIR, "Extracted_Tags_Only_Rules.csv"),
}

KEYWORD_DATA_FILES = {
    "All_Guidelines": os.path.join(KEYWORDS_DATA_DIR, "Extracted_Keywords_All_Guidelines.csv"),
    "Only_Rules":     os.path.join(KEYWORDS_DATA_DIR, "Extracted_Keywords_Only_Rules.csv"),
}

# Expected cluster filenames
TAG_CLUSTER_FILES = {
    ("All_Guidelines", "All"):  os.path.join(TAGS_CLUSTER_DIR, "Clusters_Tags_All_Guidelines_All.csv"),
    ("All_Guidelines", "Min2"): os.path.join(TAGS_CLUSTER_DIR, "Clusters_Tags_All_Guidelines_Min2.csv"),
    ("Only_Rules",     "All"):  os.path.join(TAGS_CLUSTER_DIR, "Clusters_Tags_Only_Rules_All.csv"),
    ("Only_Rules",     "Min2"): os.path.join(TAGS_CLUSTER_DIR, "Clusters_Tags_Only_Rules_Min2.csv"),
}

KEYWORD_CLUSTER_FILES = {
    ("All_Guidelines", "All"):  os.path.join(KEYWORDS_CLUSTER_DIR, "Clusters_Keywords_All_Guidelines_All.csv"),
    ("All_Guidelines", "Min2"): os.path.join(KEYWORDS_CLUSTER_DIR, "Clusters_Keywords_All_Guidelines_Min2.csv"),
    ("Only_Rules",     "All"):  os.path.join(KEYWORDS_CLUSTER_DIR, "Clusters_Keywords_Only_Rules_All.csv"),
    ("Only_Rules",     "Min2"): os.path.join(KEYWORDS_CLUSTER_DIR, "Clusters_Keywords_Only_Rules_Min2.csv"),
}

# Visualization settings
BACKGROUND_COLOR = "white"
COLOR_MAP = "viridis"
MAX_WORDS = 150
FIGSIZE_SINGLE = (10, 6)
FIGSIZE_COMBINED = (18, 10)


# ----------------------------
# HELPER FUNCTIONS
# ----------------------------
def compute_binary_frequencies(data_file, word_label: str):
    """
    Read a binary matrix file (first column = rule code, remaining columns = one column per word)
    and compute the frequency of each word (column sum).
    """
    print(f"\n📂 Computing {word_label} frequencies from: {data_file}")
    df = pd.read_csv(data_file, sep=None, engine="python")

    if df.shape[1] < 2:
        raise ValueError(f"{word_label.capitalize()} data file '{data_file}' must have at least 2 columns.")

    # First column is rule code; the rest are binary indicator columns for tags/keywords
    word_cols = df.columns[1:]
    df[word_cols] = df[word_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    freq_dict = df[word_cols].sum().to_dict()

    print(f"🔹 Computed frequencies for {len(freq_dict)} {word_label}s.")
    return freq_dict


def generate_cluster_wordclouds(cluster_file, freq_dict, word_type, scope, freq_label):
    """
    Generate weighted word clouds for each cluster and a combined image.

    word_type: "tag" or "keyword"
    scope: "All_Guidelines" or "Only_Rules"
    freq_label: "All" or "Min2"
    """
    print(f"\n=== Generating {word_type} cluster wordclouds ===")
    print(f"   Cluster file: {cluster_file}")
    df_clusters = pd.read_csv(cluster_file, sep=None, engine="python")

    if "Tag" in df_clusters.columns:
        word_col = "Tag"
    elif "Keyword" in df_clusters.columns:
        word_col = "Keyword"
    else:
        raise ValueError("Could not find 'Tag' or 'Keyword' column in cluster file.")

    if "Cluster" not in df_clusters.columns:
        raise ValueError("Cluster column missing from cluster file.")

    n_clusters = df_clusters["Cluster"].nunique()
    print(f"📦 {n_clusters} clusters found for {word_type}s.")

    # Group words by cluster
    cluster_groups = df_clusters.groupby("Cluster")[word_col].apply(list).to_dict()

    # Output subdirectory for this combination
    label = f"{scope}_{freq_label}"
    out_subdir = os.path.join(
        OUTPUT_DIR,
        word_type.capitalize(),   # "Tag" / "Keyword"
        label                     # "All_Guidelines_All" etc.
    )
    os.makedirs(out_subdir, exist_ok=True)

    all_wordclouds = []

    # Individual word clouds per cluster
    for cluster_id, words in cluster_groups.items():
        # Map each word to its global frequency (default 1 if missing)
        cluster_freq = {w: freq_dict.get(str(w), 1) for w in words}

        wc = WordCloud(
            width=1200,
            height=800,
            background_color=BACKGROUND_COLOR,
            colormap=COLOR_MAP,
            max_words=MAX_WORDS,
            prefer_horizontal=0.9,
            collocations=False,
        ).generate_from_frequencies(cluster_freq)

        plt.figure(figsize=FIGSIZE_SINGLE)
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(
            f"{word_type.capitalize()} Cluster {cluster_id} — {len(cluster_freq)} words",
            fontsize=16,
        )
        plt.tight_layout()

        cluster_path = os.path.join(
            out_subdir,
            f"{word_type.capitalize()}_Cluster_{cluster_id}_Weighted.png",
        )
        plt.savefig(cluster_path, dpi=300)
        plt.close()
        print(f"✅ Saved {word_type} cluster {cluster_id} word cloud → {cluster_path}")

        all_wordclouds.append((cluster_id, wc))

    # Combined image with all clusters
    n_cols = 3
    n_rows = (n_clusters + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=FIGSIZE_COMBINED)
    axes = axes.flatten()

    for i, (cluster_id, wc) in enumerate(all_wordclouds):
        axes[i].imshow(wc, interpolation="bilinear")
        axes[i].axis("off")
        axes[i].set_title(f"Cluster {cluster_id}", fontsize=12)

    # Hide unused plots
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    combined_path = os.path.join(
        out_subdir,
        f"All_{word_type.capitalize()}_Clusters_Weighted.png",
    )
    plt.savefig(combined_path, dpi=300)
    plt.close()
    print(f"🎨 Combined {word_type} cluster word clouds saved to '{combined_path}'")


# ----------------------------
# MAIN EXECUTION
# ----------------------------
if __name__ == "__main__":
    print("=== Cluster Word Cloud Generation (Tags + Keywords) ===")

    # Precompute frequencies per scope (reuse for All/Min2)
    tag_freqs = {}
    keyword_freqs = {}

    # TAGS: All_Guidelines and Only_Rules
    for scope_key in ["All_Guidelines", "Only_Rules"]:
        data_file = TAG_DATA_FILES.get(scope_key)
        try:
            tag_freqs[scope_key] = compute_binary_frequencies(data_file, "tag")
        except Exception as e:
            print(f"⚠️ Tag frequency computation failed for {scope_key}: {e}")
            tag_freqs[scope_key] = None

    # KEYWORDS: All_Guidelines and Only_Rules
    for scope_key in ["All_Guidelines", "Only_Rules"]:
        data_file = KEYWORD_DATA_FILES.get(scope_key)
        try:
            # Keywords now use the same binary format as tags
            keyword_freqs[scope_key] = compute_binary_frequencies(data_file, "keyword")
        except Exception as e:
            print(f"⚠️ Keyword frequency computation failed for {scope_key}: {e}")
            keyword_freqs[scope_key] = None

    # --- TAG CLUSTERS (4 variations) ---
    for scope_key in ["All_Guidelines", "Only_Rules"]:
        for freq_label in ["All", "Min2"]:
            cluster_path = TAG_CLUSTER_FILES.get((scope_key, freq_label))
            if not cluster_path or not os.path.exists(cluster_path):
                print(f"⚠️ Tag cluster file missing for {scope_key}, {freq_label}: {cluster_path}")
                continue
            if tag_freqs[scope_key] is None:
                print(f"⚠️ No tag frequencies for {scope_key}; skipping {cluster_path}")
                continue
            try:
                generate_cluster_wordclouds(
                    cluster_file=cluster_path,
                    freq_dict=tag_freqs[scope_key],
                    word_type="tag",
                    scope=scope_key,
                    freq_label=freq_label,
                )
            except Exception as e:
                print(f"⚠️ Failed to generate tag wordclouds for {scope_key}, {freq_label}: {e}")

    # --- KEYWORD CLUSTERS (4 variations) ---
    for scope_key in ["All_Guidelines", "Only_Rules"]:
        for freq_label in ["All", "Min2"]:
            cluster_path = KEYWORD_CLUSTER_FILES.get((scope_key, freq_label))
            if not cluster_path or not os.path.exists(cluster_path):
                print(f"⚠️ Keyword cluster file missing for {scope_key}, {freq_label}: {cluster_path}")
                continue
            if keyword_freqs[scope_key] is None:
                print(f"⚠️ No keyword frequencies for {scope_key}; skipping {cluster_path}")
                continue
            try:
                generate_cluster_wordclouds(
                    cluster_file=cluster_path,
                    freq_dict=keyword_freqs[scope_key],
                    word_type="keyword",
                    scope=scope_key,
                    freq_label=freq_label,
                )
            except Exception as e:
                print(f"⚠️ Failed to generate keyword wordclouds for {scope_key}, {freq_label}: {e}")

    print("\n✅ All cluster word cloud generation completed successfully!")
