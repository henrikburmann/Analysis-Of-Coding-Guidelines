import pandas as pd
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# ----------------------------
# CONFIGURATION
# ----------------------------

TAG_FILE = "../../Input_files/Tags_rules_binary.csv"
KEYWORD_FILE = "../../Input_files/Merged_Keywords_with_Meta_Only_Rules.xlsx"  # or Keywords_Lemma.xlsx
OUTPUT_DIR = "../../Results/Only_Rules/WordClouds"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# TAG WORD CLOUD
# ----------------------------
def create_tag_wordcloud():
    print("\n🔹 Generating tag word cloud...")
    df = pd.read_csv(TAG_FILE, sep=None, engine="python")

    # Identify tag columns (skip rule + meta)
    tag_cols = df.columns[4:]
    df[tag_cols] = df[tag_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    # Count how many rules each tag appears in
    tag_counts = df[tag_cols].sum().sort_values(ascending=False)

    # Build frequency dictionary
    freq_dict = tag_counts.to_dict()

    # Create word cloud
    wc = WordCloud(width=1600, height=1000,
                   background_color="white",
                   colormap="viridis",
                   prefer_horizontal=0.9,
                   max_words=200,
                   collocations=False).generate_from_frequencies(freq_dict)

    # Plot and save
    plt.figure(figsize=(14, 8))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Tag Frequency Word Cloud", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Tag_WordCloud.png"), dpi=300)
    plt.close()

    print(f"✅ Saved tag word cloud to '{os.path.join(OUTPUT_DIR, 'Tag_WordCloud.png')}'")


# ----------------------------
# KEYWORD WORD CLOUD
# ----------------------------
def create_keyword_wordcloud():
    print("\n🔹 Generating keyword word cloud...")
    df = pd.read_excel(KEYWORD_FILE)

    # Identify keyword columns (after rule/meta)
    keyword_cols = df.columns[4:]
    keywords = df[keyword_cols].astype(str).values.flatten()

    # Clean up list: remove blanks, NaNs, "nan"
    keywords = [kw.strip().lower() for kw in keywords if isinstance(kw, str) and kw.strip().lower() not in ["", "nan"]]

    # Compute frequencies
    keyword_series = pd.Series(keywords)
    keyword_counts = keyword_series.value_counts()
    freq_dict = keyword_counts.to_dict()

    # Create word cloud
    wc = WordCloud(width=1600, height=1000,
                   background_color="white",
                   colormap="plasma",
                   prefer_horizontal=0.9,
                   max_words=200,
                   collocations=False).generate_from_frequencies(freq_dict)

    # Plot and save
    plt.figure(figsize=(14, 8))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Keyword Frequency Word Cloud", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Keyword_WordCloud.png"), dpi=300)
    plt.close()

    print(f"✅ Saved keyword word cloud to '{os.path.join(OUTPUT_DIR, 'Keyword_WordCloud.png')}'")


# ----------------------------
# RUN BOTH
# ----------------------------
if __name__ == "__main__":
    create_tag_wordcloud()
    create_keyword_wordcloud()
    print("\n🎨 Word cloud generation complete!")
