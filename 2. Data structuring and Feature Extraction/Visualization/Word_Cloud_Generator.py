import pandas as pd
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt


# ----------------------------
# CONFIGURATION
# ----------------------------

P1_ALL_GUIDELINES_FILE = "../Output/Phase 1/Extracted_Tags_All_Guidelines.csv"
P1_ONLY_RULES_FILE     = "../Output/Phase 1/Extracted_Tags_Only_Rules.csv"

P2_ALL_GUIDELINES_FILE = "../Output/Phase 2/Extracted_Tags_All_Guidelines.csv"
P2_ONLY_RULES_FILE     = "../Output/Phase 2/Extracted_Tags_Only_Rules.csv"
# NEW DIRECTORIES
P1_OUTPUT_DIR = "../Output/Visualization/WordClouds/Phase 1"
P2_OUTPUT_DIR = "../Output/Visualization/WordClouds/Phase 2"

os.makedirs(P1_OUTPUT_DIR, exist_ok=True)
os.makedirs(P2_OUTPUT_DIR, exist_ok=True)


def _output_path_for(input_path: str, out_dir: str) -> str:
    """Build output PNG path from input file: same name + '_WordCloud.png'."""
    base = os.path.basename(input_path)
    name, _ = os.path.splitext(base)
    return os.path.join(out_dir, f"{name}_WordCloud.png")


def _create_binary_wordcloud(input_file: str, out_dir: str,
                             title: str, colormap: str, label: str):
    """
    Generic wordcloud creator for binary matrices:
    - First column = rule code
    - Remaining columns = one word per column (0/1 or counts)
    """
    print(f"\n🔹 Generating {label} word cloud for: {input_file}")
    df = pd.read_csv(input_file, sep=None, engine="python")

    if df.shape[1] < 2:
        raise ValueError(f"{label.capitalize()} file '{input_file}' must have at least 2 columns.")

    word_cols = df.columns[1:]
    df[word_cols] = df[word_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    word_counts = df[word_cols].sum().sort_values(ascending=False)
    freq_dict = word_counts.to_dict()

    if not freq_dict:
        print(f"⚠️ No {label}s found with nonzero counts; skipping word cloud.")
        return

    wc = WordCloud(
        width=1600,
        height=1000,
        background_color="white",
        colormap=colormap,
        prefer_horizontal=0.9,
        max_words=500,
        collocations=False,
    ).generate_from_frequencies(freq_dict)

    plt.figure(figsize=(14, 8))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    #To add title back uncomment the next line
    # plt.title(title, fontsize=18)
    plt.tight_layout()

    out_path = _output_path_for(input_file, out_dir)
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"✅ Saved {label} word cloud to '{out_path}'")


# ----------------------------
# P1 TAG WORD CLOUD
# ----------------------------
def P1_create_tag_wordcloud(tag_file: str, isOnlyRules: bool):
    _create_binary_wordcloud(
        input_file=tag_file,
        out_dir=P1_OUTPUT_DIR,
        title="Phase 1 - Tag Frequency Word Cloud - " + ("Only Rules" if isOnlyRules else "All Guidelines"),
        colormap="viridis",
        label="tag",
    )


# ----------------------------
# P2 TAG WORD CLOUD
# ----------------------------
def P2_create_tag_wordcloud(tag_file: str, isOnlyRules: bool):
    _create_binary_wordcloud(
        input_file=tag_file,
        out_dir=P2_OUTPUT_DIR,
        title="Phase 2 - Tag Frequency Word Cloud - " + ("Only Rules" if isOnlyRules else "All Guidelines"),
        colormap="plasma",
        label="tag",
    )


# ----------------------------
# RUN ALL FOUR
# ----------------------------
if __name__ == "__main__":
    # P1 Tags → Visualization/Phase 2
    P1_create_tag_wordcloud(P1_ALL_GUIDELINES_FILE, False)
    P1_create_tag_wordcloud(P1_ONLY_RULES_FILE, True)

    # P2 Tags → Visualization/Phase 2
    P2_create_tag_wordcloud(P2_ALL_GUIDELINES_FILE, False)
    P2_create_tag_wordcloud(P2_ONLY_RULES_FILE, True)

    print("\n🎨 Word cloud generation complete!")
