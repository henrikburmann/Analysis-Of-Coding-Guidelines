import pandas as pd
import os

# ----------------------------
# CONFIGURATION
# ----------------------------
BINARY_FILE = "../Input_files/Tags_all_rules_and_recommendations_binary.csv"
KEYWORD_FILE = "../../Keyword_extraction/Results/Keywords_Lemma.xlsx"
OUTPUT_FILE = "Merged_Keywords_with_Meta.xlsx"
OUTPUT_DIR = "../Input_files"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# LOAD FILES
# ----------------------------
# Load binary tag file (with meta columns)
df_binary = pd.read_csv(BINARY_FILE, sep=None, engine="python")

# Load keyword file
df_keywords = pd.read_excel(KEYWORD_FILE)

# ----------------------------
# CHECK AND ALIGN RULE COLUMN
# ----------------------------
rule_col_binary = df_binary.columns[0]
rule_col_keywords = df_keywords.columns[0]

# Normalize rule names (remove spaces, ensure string type)
df_binary[rule_col_binary] = df_binary[rule_col_binary].astype(str).str.strip()
df_keywords[rule_col_keywords] = df_keywords[rule_col_keywords].astype(str).str.strip()

# ----------------------------
# SELECT META COLUMNS
# ----------------------------
meta_cols = df_binary.columns[1:4]  # Columns B–D: meta info
df_meta = df_binary[[rule_col_binary] + list(meta_cols)]

# ----------------------------
# MERGE FILES BY RULE
# ----------------------------
df_merged = pd.merge(df_keywords, df_meta, how="left", left_on=rule_col_keywords, right_on=rule_col_binary)

# Drop duplicate rule column if created by merge
if rule_col_binary != rule_col_keywords:
    df_merged.drop(columns=[rule_col_binary], inplace=True)

# Reorder columns: Rule + meta + keywords
meta_cols_named = ["Not detectable", "Tools listed", "Program semantics needed"]
df_merged.rename(columns=dict(zip(meta_cols, meta_cols_named)), inplace=True)

first_col = df_keywords.columns[0]
df_merged = df_merged[[first_col] + meta_cols_named + [c for c in df_keywords.columns[1:]]]

# ----------------------------
# SAVE OUTPUT
# ----------------------------
out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
df_merged.to_excel(out_path, index=False)

print(f"✅ Merged {len(df_merged)} rules.")
print(f"✅ Saved merged file to '{out_path}'")
