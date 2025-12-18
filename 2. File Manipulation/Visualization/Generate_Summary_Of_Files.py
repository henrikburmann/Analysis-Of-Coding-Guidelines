import pandas as pd
import numpy as np
import os

# --------------------------------------------------
# CONFIG: input files and output directory
# --------------------------------------------------
# 👇 Replace these paths with your actual file locations
INPUT_FILES = {
    "Phase_1_All_Guidelines": "../Output/Phase 1/Extracted_Tags_All_Guidelines.csv",
    "Phase_1_Only_Rules":  "../Output/Phase 1/Extracted_Tags_Only_Rules.csv",
    "Phase_2_All_Guidelines": "../Output/Phase 2/Extracted_Tags_All_Guidelines.csv",
    "Phase_2_Only_Rules": "../Output/Phase 2/Extracted_Tags_Only_Rules.csv",
}

OUTPUT_DIR = "../Output/Visualization/Summary_of_Files"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def analyze_binary_file(label: str, path: str):
    """
    For a given binary feature file, compute:

      TAG SUMMARY
      -----------
      1) Number of tags with at least one occurrence
      2) Number of tags with exactly one occurrence
      3) Number of guidelines/rules that only have globally unique tags
         (and list their rule codes)
      4) Mean number of tags per guideline/rule
      5) Mean number of occurrences per tag

      FEATURE DESCRIPTOR SUMMARY
      --------------------------
      A "feature descriptor" is defined as a tag that occurs at least twice.

      For descriptors:
      a) Number of feature descriptors
      b) Mean number of feature descriptors per guideline/rule
      c) Mean number of occurrences per descriptor

    Assumes:
      - Column 0: rule/guideline code (string)
      - Columns 1..N: binary tag/keyword columns (0/1)
    """
    print(f"\n=== {label} ===")
    print(f"Reading: {path}")

    df = pd.read_csv(path)

    # First column: rule/guideline identifier
    rule_col = df.columns[0]
    tag_cols = df.columns[1:]

    matrix = df[tag_cols].to_numpy(dtype=int)
    n_guidelines, n_tags = matrix.shape

    # Tag occurrence counts (over all guidelines)
    tag_counts = matrix.sum(axis=0)

    # ---------- TAG SUMMARY ----------

    # 1) Tags with at least one occurrence
    num_tags_at_least_one = int((tag_counts > 0).sum())

    # 2) Tags with exactly one occurrence (globally unique tags)
    num_tags_exactly_one = int((tag_counts == 1).sum())

    # Mask of globally unique tags (per column)
    unique_tag_mask = (tag_counts == 1)

    # 3) Guidelines that ONLY have globally unique tags
    guidelines_only_unique = []
    if unique_tag_mask.any():
        for i in range(n_guidelines):
            row = matrix[i, :]  # tag vector for guideline i

            # Skip guidelines with no tags at all
            if row.sum() == 0:
                continue

            # Tags that guideline i uses
            row_mask = (row == 1)

            # Condition:
            #  - all used tags are globally unique
            #  - and at least one used tag is globally unique
            if np.all(row_mask[~unique_tag_mask] == 0) and np.any(row_mask[unique_tag_mask]):
                guidelines_only_unique.append(df.iloc[i][rule_col])

    num_guidelines_only_unique = len(guidelines_only_unique)

    # 4) Mean number of tags per guideline/rule
    tags_per_guideline = matrix.sum(axis=1)
    mean_tags_per_guideline = float(tags_per_guideline.mean()) if n_guidelines > 0 else 0.0

    # 5) Mean number of occurrences per tag
    mean_occurrences_per_tag = float(tag_counts.mean()) if n_tags > 0 else 0.0

    # ---------- FEATURE DESCRIPTOR SUMMARY ----------
    # A feature descriptor = tag with at least 2 occurrences
    descriptor_mask = (tag_counts >= 2)
    num_descriptors = int(descriptor_mask.sum())

    if num_descriptors > 0:
        # per-guideline descriptor counts: sum only descriptor columns
        descriptor_matrix = matrix[:, descriptor_mask]
        descriptors_per_guideline = descriptor_matrix.sum(axis=1)
        mean_descriptors_per_guideline = float(descriptors_per_guideline.mean())
        mean_occurrences_per_descriptor = float(tag_counts[descriptor_mask].mean())
    else:
        mean_descriptors_per_guideline = 0.0
        mean_occurrences_per_descriptor = 0.0

    # ---------- PRINT RESULTS ----------
    print(f"Number of guidelines/rules: {n_guidelines}")
    print(f"Number of tags/keywords: {n_tags}")
    print(f"1) Tags with ≥1 occurrence: {num_tags_at_least_one}")
    print(f"2) Tags with exactly 1 occurrence: {num_tags_exactly_one}")
    print(f"3) Guidelines with ONLY globally-unique tags: {num_guidelines_only_unique}")
    if guidelines_only_unique:
        print(f"   Rule codes: {', '.join(map(str, guidelines_only_unique))}")
    print(f"4) Mean number of tags per guideline/rule: {mean_tags_per_guideline:.3f}")
    print(f"5) Mean number of occurrences per tag: {mean_occurrences_per_tag:.3f}")

    print("\nFeature descriptor summary (tags with ≥2 occurrences):")
    print(f"   Number of feature descriptors: {num_descriptors}")
    print(f"   Mean number of descriptors per guideline/rule: {mean_descriptors_per_guideline:.3f}")
    print(f"   Mean number of occurrences per descriptor: {mean_occurrences_per_descriptor:.3f}")

    # ---------- SAVE RESULTS ----------
    rows = []

    # Row 1: full tag summary
    rows.append({
        "Label": label,
        "SummaryType": "Tags",
        "Num_guidelines_rules": n_guidelines,
        "Num_tags_keywords": n_tags,
        "Tags_with_>=1_occurrence": num_tags_at_least_one,
        "Tags_with_exactly_1_occurrence": num_tags_exactly_one,
        "Guidelines_with_only_unique_tags": num_guidelines_only_unique,
        "Rule_codes_only_unique_tags": ", ".join(map(str, guidelines_only_unique)) if guidelines_only_unique else "",
        "Mean_tags_per_guideline": mean_tags_per_guideline,
        "Mean_occurrences_per_tag": mean_occurrences_per_tag,
        "Num_feature_descriptors": "",
        "Mean_descriptors_per_guideline": "",
        "Mean_occurrences_per_descriptor": "",
    })

    # Row 2: feature descriptor summary
    rows.append({
        "Label": label,
        "SummaryType": "FeatureDescriptors",
        "Num_guidelines_rules": n_guidelines,
        "Num_tags_keywords": n_tags,
        "Tags_with_>=1_occurrence": "",
        "Tags_with_exactly_1_occurrence": "",
        "Guidelines_with_only_unique_tags": "",
        "Rule_codes_only_unique_tags": "",
        "Mean_tags_per_guideline": "",
        "Mean_occurrences_per_tag": "",
        "Num_feature_descriptors": num_descriptors,
        "Mean_descriptors_per_guideline": mean_descriptors_per_guideline,
        "Mean_occurrences_per_descriptor": mean_occurrences_per_descriptor,
    })

    out_df = pd.DataFrame(rows)

    out_path = os.path.join(OUTPUT_DIR, f"{label}_Feature_Stats.csv")
    out_df.to_csv(out_path, index=False)
    print(f"→ Stats written to: {out_path}")


def main():
    for label, path in INPUT_FILES.items():
        try:
            analyze_binary_file(label, path)
        except FileNotFoundError:
            print(f"\n[WARN] File not found for {label}: {path}")
        except Exception as e:
            print(f"\n[ERROR] Problem processing {label} ({path}): {e}")


if __name__ == "__main__":
    main()
