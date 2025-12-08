import pandas as pd
import os
from collections import Counter
from itertools import combinations

# ----------------------------
# CONFIGURATION
# ----------------------------

TAGS_ALL_GUIDELINES_FILE = "../Output/Tags/Extracted_Tags_All_Guidelines.csv"
TAGS_ONLY_RULES_FILE     = "../Output/Tags/Extracted_Tags_Only_Rules.csv"

KEYWORDS_ALL_GUIDELINES_FILE = "../Output/Keywords/Extracted_Keywords_All_Guidelines.csv"
KEYWORDS_ONLY_RULES_FILE     = "../Output/Keywords/Extracted_Keywords_Only_Rules.csv"

# Output base directories
BASE_OUTPUT_DIR = "../Output/Visualization/NumberOfOccurencesList"
TAGS_OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, "Tags")
KEYWORDS_OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, "Keywords")

os.makedirs(TAGS_OUTPUT_DIR, exist_ok=True)
os.makedirs(KEYWORDS_OUTPUT_DIR, exist_ok=True)


def _output_path_for_counts(input_path: str, out_dir: str) -> str:
    """Build output CSV path for single-item counts."""
    base = os.path.basename(input_path)
    name, _ = os.path.splitext(base)
    return os.path.join(out_dir, f"{name}_NumberOfOccurences.csv")


def _output_path_for_cooccurrences(input_path: str, out_dir: str) -> str:
    """Build output CSV path for pair co-occurrence counts."""
    base = os.path.basename(input_path)
    name, _ = os.path.splitext(base)
    return os.path.join(out_dir, f"{name}_Cooccurrences.csv")


# ----------------------------
# TAG OCCURRENCE + CO-OCCURRENCE
# ----------------------------
def create_tag_occurrence_and_cooccurrence(tag_file: str):
    print(f"\n🔹 Processing tags for: {tag_file}")
    df = pd.read_csv(tag_file, sep=None, engine="python")

    if df.shape[1] < 2:
        raise ValueError(f"Tag file '{tag_file}' must have at least 2 columns (rule code + tags).")

    # Detect tag columns (binary 0/1, excluding first column)
    candidate_cols = df.columns[1:]
    tag_cols = []
    for c in candidate_cols:
        vals = pd.to_numeric(df[c], errors="coerce")
        uniq = set(vals.dropna().unique().tolist())
        if uniq and uniq.issubset({0, 1}):
            tag_cols.append(c)

    if not tag_cols:
        raise ValueError(
            f"Could not detect any binary tag columns (0/1) in file '{tag_file}'."
        )

    # Normalize tag columns to int 0/1
    df[tag_cols] = df[tag_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    # ---- Single-tag counts ----
    tag_counts = df[tag_cols].sum().sort_values(ascending=False)
    counts_df = tag_counts.reset_index()
    counts_df.columns = ["Tag", "Count"]

    counts_out_path = _output_path_for_counts(tag_file, TAGS_OUTPUT_DIR)
    counts_df.to_csv(counts_out_path, index=False)
    print(f"✅ Saved tag occurrence list to '{counts_out_path}'")

    # ---- Co-occurrence counts ----
    pair_counter = Counter()

    for _, row in df[tag_cols].iterrows():
        # Tags present in this guideline
        active_tags = [col for col in tag_cols if row[col] == 1]
        # Count pairs of distinct tags (no self-pairs)
        for a, b in combinations(sorted(active_tags), 2):
            pair_counter[(a, b)] += 1

    if not pair_counter:
        print("⚠️ No co-occurring tag pairs found; skipping co-occurrence file.")
        return

    pairs_data = [
        {"Tag1": t1, "Tag2": t2, "Count": count}
        for (t1, t2), count in pair_counter.items()
        if count > 0
    ]

    pairs_df = pd.DataFrame(pairs_data).sort_values(by="Count", ascending=False)

    coocc_out_path = _output_path_for_cooccurrences(tag_file, TAGS_OUTPUT_DIR)
    pairs_df.to_csv(coocc_out_path, index=False)
    print(f"✅ Saved tag co-occurrence list to '{coocc_out_path}'")


# ----------------------------
# KEYWORD OCCURRENCE + CO-OCCURRENCE
# ----------------------------
def create_keyword_occurrence_and_cooccurrence(keyword_file: str):
    print(f"\n🔹 Processing keywords for: {keyword_file}")
    df = pd.read_csv(keyword_file, sep=None, engine="python")

    if df.shape[1] < 2:
        raise ValueError(
            f"Keyword file '{keyword_file}' must have at least 2 columns (rule code + keywords)."
        )

    # Detect keyword columns:
    #   Rule code | Keyword 1..4 | Score Keyword 1..4
    keyword_cols = [
        c
        for c in df.columns
        if c.strip().lower().startswith("keyword") and "score" not in c.strip().lower()
    ]

    # Fallback: assume columns 1..4 are keywords
    if not keyword_cols and len(df.columns) >= 5:
        keyword_cols = df.columns[1:5]

    if not keyword_cols:
        raise ValueError(f"Could not determine keyword columns in file '{keyword_file}'.")

    # ---- Flatten & clean all keywords for single-counts ----
    all_keywords = df[keyword_cols].astype(str).values.flatten()

    cleaned_keywords = [
        kw.strip().lower()
        for kw in all_keywords
        if isinstance(kw, str) and kw.strip() and kw.strip().lower() != "nan"
    ]

    if not cleaned_keywords:
        print("⚠️ No keywords found; skipping occurrence & co-occurrence.")
        return

    # Single keyword counts
    keyword_series = pd.Series(cleaned_keywords)
    keyword_counts = keyword_series.value_counts().sort_values(ascending=False)

    counts_df = keyword_counts.reset_index()
    counts_df.columns = ["Keyword", "Count"]

    counts_out_path = _output_path_for_counts(keyword_file, KEYWORDS_OUTPUT_DIR)
    counts_df.to_csv(counts_out_path, index=False)
    print(f"✅ Saved keyword occurrence list to '{counts_out_path}'")

    # ---- Co-occurrence counts ----
    pair_counter = Counter()

    for _, row in df[keyword_cols].iterrows():
        # Clean & normalize row keywords
        kws = [
            str(v).strip().lower()
            for v in row.values
            if isinstance(v, str) and v.strip() and v.strip().lower() != "nan"
        ]
        # Use unique keywords per guideline to avoid duplicate pairs within one row
        unique_kws = sorted(set(kws))
        for a, b in combinations(unique_kws, 2):
            pair_counter[(a, b)] += 1

    if not pair_counter:
        print("⚠️ No co-occurring keyword pairs found; skipping co-occurrence file.")
        return

    pairs_data = [
        {"Keyword1": k1, "Keyword2": k2, "Count": count}
        for (k1, k2), count in pair_counter.items()
        if count > 0
    ]

    pairs_df = pd.DataFrame(pairs_data).sort_values(by="Count", ascending=False)

    coocc_out_path = _output_path_for_cooccurrences(keyword_file, KEYWORDS_OUTPUT_DIR)
    pairs_df.to_csv(coocc_out_path, index=False)
    print(f"✅ Saved keyword co-occurrence list to '{coocc_out_path}'")


# ----------------------------
# RUN ALL FOUR
# ----------------------------
if __name__ == "__main__":
    # Tags: counts + co-occurrences
    create_tag_occurrence_and_cooccurrence(TAGS_ALL_GUIDELINES_FILE)
    create_tag_occurrence_and_cooccurrence(TAGS_ONLY_RULES_FILE)

    # Keywords: counts + co-occurrences
    create_keyword_occurrence_and_cooccurrence(KEYWORDS_ALL_GUIDELINES_FILE)
    create_keyword_occurrence_and_cooccurrence(KEYWORDS_ONLY_RULES_FILE)

    print("\n📊 Number-of-occurrences and co-occurrence list generation complete!")
