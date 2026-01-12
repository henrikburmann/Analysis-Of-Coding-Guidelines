import pandas as pd
import os
from collections import Counter
from itertools import combinations

# ----------------------------
# CONFIGURATION
# ----------------------------

PHASE_1_ALL_GUIDELINES_FILE = "../Output/Phase 1/Extracted_Tags_All_Guidelines.csv"
PHASE_1_ONLY_RULES_FILE     = "../Output/Phase 1/Extracted_Tags_Only_Rules.csv"

PHASE_2_ALL_GUIDELINES_FILE = "../Output/Phase 2/Extracted_Tags_All_Guidelines.csv"
PHASE_2_ONLY_RULES_FILE     = "../Output/Phase 2/Extracted_Tags_Only_Rules.csv"

# Output base directories
BASE_OUTPUT_DIR = "../Output/Visualization/NumberOfOccurencesList"
PHASE_1_OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, "Phase_1_Tags")
PHASE_2_OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, "Phase_2_Tags")

os.makedirs(PHASE_1_OUTPUT_DIR, exist_ok=True)
os.makedirs(PHASE_2_OUTPUT_DIR, exist_ok=True)
from pathlib import Path

from pathlib import Path

def _phase_output_dir_for(tag_file: str) -> str:
    p = Path(tag_file).as_posix()
    if "/Phase 1/" in p:
        return PHASE_1_OUTPUT_DIR
    if "/Phase 2/" in p:
        return PHASE_2_OUTPUT_DIR
    raise ValueError(f"Cannot infer phase from input path: {tag_file}")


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

    out_dir = _phase_output_dir_for(tag_file)
    counts_out_path = _output_path_for_counts(tag_file, out_dir)
    coocc_out_path  = _output_path_for_cooccurrences(tag_file, out_dir)
    
    print(f"\n🔹 Processing tags for: {tag_file}")
    df = pd.read_csv(tag_file, sep=None, engine="python")

    if df.shape[1] < 2:
        raise ValueError(f"Tag file '{tag_file}' must have at least 2 columns (rule code + tags).")

    candidate_cols = df.columns[1:]
    tag_cols = []
    for c in candidate_cols:
        vals = pd.to_numeric(df[c], errors="coerce")
        uniq = set(vals.dropna().unique().tolist())
        if uniq and uniq.issubset({0, 1}):
            tag_cols.append(c)

    if not tag_cols:
        raise ValueError(f"Could not detect any binary tag columns (0/1) in file '{tag_file}'.")

    df[tag_cols] = df[tag_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    tag_counts = df[tag_cols].sum().sort_values(ascending=False)
    counts_df = tag_counts.reset_index()
    counts_df.columns = ["Tag", "Count"]

    out_dir = _phase_output_dir_for(tag_file)  # ✅ add this

    counts_out_path = _output_path_for_counts(tag_file, out_dir)  # ✅ changed
    counts_df.to_csv(counts_out_path, index=False)
    print(f"✅ Saved tag occurrence list to '{counts_out_path}'")

    pair_counter = Counter()
    for _, row in df[tag_cols].iterrows():
        active_tags = [col for col in tag_cols if row[col] == 1]
        for a, b in combinations(sorted(active_tags), 2):
            pair_counter[(a, b)] += 1

    if not pair_counter:
        print("⚠️ No co-occurring tag pairs found; skipping co-occurrence file.")
        return

    pairs_data = [{"Tag1": t1, "Tag2": t2, "Count": count} for (t1, t2), count in pair_counter.items() if count > 0]
    pairs_df = pd.DataFrame(pairs_data).sort_values(by="Count", ascending=False)

    coocc_out_path = _output_path_for_cooccurrences(tag_file, out_dir)  # ✅ changed
    pairs_df.to_csv(coocc_out_path, index=False)
    print(f"✅ Saved tag co-occurrence list to '{coocc_out_path}'")



# ----------------------------
# RUN ALL FOUR
# ----------------------------
if __name__ == "__main__":
    # Tags: counts + co-occurrences
    create_tag_occurrence_and_cooccurrence(PHASE_1_ALL_GUIDELINES_FILE)
    create_tag_occurrence_and_cooccurrence(PHASE_1_ONLY_RULES_FILE)
    create_tag_occurrence_and_cooccurrence(PHASE_2_ALL_GUIDELINES_FILE)
    create_tag_occurrence_and_cooccurrence(PHASE_2_ONLY_RULES_FILE)
    print("\n📊 Number-of-occurrences and co-occurrence list generation complete!")
