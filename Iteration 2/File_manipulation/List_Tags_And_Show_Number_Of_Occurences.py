import pandas as pd
import os

# ----------------------------
# CONFIGURATION
# ----------------------------
INPUT_FILE = "../Input_files/Tags_rules_binary.csv"
OUTPUT_FILE = "Tag_Occurrences.xlsx"
OUTPUT_DIR = "../Results/Only_Rules/Tag_Lists"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv(INPUT_FILE, sep=None, engine="python")

# Identify columns
rule_col = df.columns[0]
meta_cols = df.columns[1:4]  # ["Not detectable", "Tools listed", "Program semantics needed"]
tag_cols = df.columns[4:]

print(f"Loaded {len(df)} rules and {len(tag_cols)} tag columns.")

# Ensure numeric (handle cases where 0/1 are strings)
df[tag_cols] = df[tag_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

# ----------------------------
# COUNT TAG OCCURRENCES
# ----------------------------
tag_counts = df[tag_cols].sum(axis=0)  # count of rules per tag
tag_counts = tag_counts.sort_values(ascending=False)

# Convert to DataFrame
df_counts = tag_counts.reset_index()
df_counts.columns = ["Tag", "Occurrences"]

# Add basic statistics
total_rules = len(df)
df_counts["Percentage of rules"] = (df_counts["Occurrences"] / total_rules * 100).round(2)

print(f"✅ Computed occurrences for {len(df_counts)} tags.")

# ----------------------------
# SAVE OUTPUT
# ----------------------------
out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
df_counts.to_excel(out_path, index=False)

print(f"✅ Saved tag occurrence list to '{out_path}'")
