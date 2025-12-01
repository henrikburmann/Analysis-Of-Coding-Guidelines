import pandas as pd
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ----------------------------
# CONFIGURATION
# ----------------------------
TAG_CLUSTER_FILE = "../../Results/All_Rules_And_Recs/Clustering/Tags__Louvain_Jaccard_Without_Single_Tags/TagClusters_Louvain_Jaccard.xlsx"
TAG_DATA_FILE = "../../Input_files/Tags_all_rules_and_recommendations_binary.csv"

KEYWORD_CLUSTER_FILE = "../../Results/All_Rules_And_Recs/Clustering/Keyword_Cooccurrence_Louvain_Jaccard/KeywordClusters_Louvain_Jaccard_Remove_Single.xlsx"
KEYWORD_DATA_FILE = "../../Input_files/Merged_Keywords_with_Meta_All_Rules_And_Recs.xlsx"

OUTPUT_DIR = "../../Results/All_Rules_And_Recs/WordClouds/Clusters_Weighted"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Visualization settings
BACKGROUND_COLOR = "white"
COLOR_MAP = "viridis"
MAX_WORDS = 150
FIGSIZE_SINGLE = (10, 6)
FIGSIZE_COMBINED = (18, 10)

# ----------------------------
# HELPER FUNCTIONS
# ----------------------------
def compute_tag_frequencies(data_file):
    """Read the binary tag file and compute frequency of each tag."""
    df = pd.read_csv(data_file, sep=None, engine="python")
    tag_cols = df.columns[4:]
    df[tag_cols] = df[tag_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    freq_dict = df[tag_cols].sum().to_dict()
    print(f"🔹 Computed frequencies for {len(freq_dict)} tags.")
    return freq_dict


def compute_keyword_frequencies(data_file):
    """Read the merged keyword file and compute frequency of each keyword."""
    df = pd.read_excel(data_file)
    keyword_cols = df.columns[4:]
    all_keywords = df[keyword_cols].astype(str).values.flatten()
    all_keywords = [
        kw.strip().lower() for kw in all_keywords
        if isinstance(kw, str) and kw.strip().lower() not in ["", "nan"]
    ]
    freq_series = pd.Series(all_keywords).value_counts()
    freq_dict = freq_series.to_dict()
    print(f"🔹 Computed frequencies for {len(freq_dict)} keywords.")
    return freq_dict


def generate_cluster_wordclouds(cluster_file, freq_dict, word_type):
    """Generate weighted word clouds for each cluster and combined image."""
    df_clusters = pd.read_excel(cluster_file)
    if "Tag" in df_clusters.columns:
        word_col = "Tag"
    elif "Keyword" in df_clusters.columns:
        word_col = "Keyword"
    else:
        raise ValueError("Could not find 'Tag' or 'Keyword' column in cluster file.")

    if "Cluster" not in df_clusters.columns:
        raise ValueError("Cluster column missing from cluster file.")

    n_clusters = df_clusters["Cluster"].nunique()
    print(f"\n📦 Generating word clouds for {word_type}s across {n_clusters} clusters...")

    # Group words by cluster
    cluster_groups = df_clusters.groupby("Cluster")[word_col].apply(list).to_dict()

    # Output subdirectory
    out_subdir = os.path.join(OUTPUT_DIR, word_type.capitalize())
    os.makedirs(out_subdir, exist_ok=True)

    all_wordclouds = []

    # Individual word clouds per cluster
    for cluster_id, words in cluster_groups.items():
        cluster_freq = {w: freq_dict.get(str(w).lower(), 1) for w in words}
        wc = WordCloud(
            width=1200,
            height=800,
            background_color=BACKGROUND_COLOR,
            colormap=COLOR_MAP,
            max_words=MAX_WORDS,
            prefer_horizontal=0.9,
            collocations=False
        ).generate_from_frequencies(cluster_freq)

        # Save individual word cloud
        plt.figure(figsize=FIGSIZE_SINGLE)
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"{word_type.capitalize()} Cluster {cluster_id} — {len(cluster_freq)} words", fontsize=16)
        plt.tight_layout()
        cluster_path = os.path.join(out_subdir, f"{word_type.capitalize()}_Cluster_{cluster_id}_Weighted.png")
        plt.savefig(cluster_path, dpi=300)
        plt.close()
        print(f"✅ Saved {word_type} cluster {cluster_id} word cloud.")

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
    combined_path = os.path.join(out_subdir, f"All_{word_type.capitalize()}_Clusters_Weighted.png")
    plt.savefig(combined_path, dpi=300)
    plt.close()
    print(f"🎨 Combined {word_type} cluster word clouds saved to '{combined_path}'")


# ----------------------------
# MAIN EXECUTION
# ----------------------------
if __name__ == "__main__":
    print("=== Cluster Word Cloud Generation (Tags + Keywords) ===")

    # --- TAGS ---
    try:
        tag_freqs = compute_tag_frequencies(TAG_DATA_FILE)
        generate_cluster_wordclouds(TAG_CLUSTER_FILE, tag_freqs, "tag")
    except Exception as e:
        print(f"⚠️ Tag processing skipped due to error: {e}")

    # --- KEYWORDS ---
    try:
        keyword_freqs = compute_keyword_frequencies(KEYWORD_DATA_FILE)
        generate_cluster_wordclouds(KEYWORD_CLUSTER_FILE, keyword_freqs, "keyword")
    except Exception as e:
        print(f"⚠️ Keyword processing skipped due to error: {e}")

    print("\n✅ All word cloud generation completed successfully!")
