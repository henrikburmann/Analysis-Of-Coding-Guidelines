import pandas as pd
import os

# === CONFIG ===
KEYWORD_FILE = "../1. Feature Descriptor Extraction/Output/Extracted_Keywords.xlsx"

split_marker = "R00 - 50"  # first rule of recommendations

OUTPUT_All_Guidelines_File = "Output/Keywords/Extracted_Keywords_All_Guidelines.csv"
OUTPUT_Only_Rules_File     = "Output/Keywords/Extracted_Keywords_Only_Rules.csv"

os.makedirs(os.path.dirname(OUTPUT_All_Guidelines_File), exist_ok=True)

# === LOAD XLSX ===
df_raw = pd.read_excel(KEYWORD_FILE, dtype=str)

# Assume first column contains rule codes
rule_col = df_raw.columns[0]

# --- Detect keyword columns (ignore score columns) -------------------------
def detect_keyword_columns(df):
    # Prefer columns starting with "Keyword" and not containing "score"
    cols = [
        c
        for c in df.columns
        if c.strip().lower().startswith("keyword")
        and "score" not in c.strip().lower()
    ]
    # Fallback: if nothing found and we have at least 5 columns,
    # assume columns 2–5 are keyword columns
    if not cols and len(df.columns) >= 5:
        cols = list(df.columns[1:5])
    if not cols:
        raise ValueError("Could not determine keyword columns in the input file.")
    return cols

keyword_cols = detect_keyword_columns(df_raw)

# --- Build binary keyword matrix ------------------------------------------
kw_long = df_raw.melt(
    id_vars=[rule_col],
    value_vars=keyword_cols,
    value_name="keyword"
)

# Clean keyword entries
kw_long["keyword"] = (
    kw_long["keyword"]
    .astype(str)
    .str.strip()
    .str.lower()
)

kw_long = kw_long[
    (kw_long["keyword"].notna()) &
    (kw_long["keyword"] != "") &
    (kw_long["keyword"] != "nan")
]

if kw_long.empty:
    print("⚠️ No valid keywords found; output will contain only rule codes.")
    keyword_binary = df_raw[[rule_col]].copy()
else:
    kw_long["value"] = 1
    kw_pivot = kw_long.pivot_table(
        index=rule_col,
        columns="keyword",
        values="value",
        aggfunc="max",
        fill_value=0,
    )
    keyword_binary = kw_pivot.reset_index()

# === FIND SPLIT MARKER IN BINARY MATRIX ===
marker_index = keyword_binary[keyword_binary[rule_col].astype(str).str.strip() == split_marker].index
if len(marker_index) == 0:
    raise ValueError(f"Rule code '{split_marker}' not found in column '{rule_col}'")

split_row = marker_index[0]

# === SPLIT DATA ===
df_rules = keyword_binary.iloc[:split_row].copy()   # Only_Rules: rows before marker
df_all   = keyword_binary.copy()                    # All_Guidelines: full binary matrix

# === REMOVE ZERO-OCCURRENCE KEYWORDS *PER FILE* ===========================
# For each file, drop keyword columns (all but rule_col) whose column sum == 0

def drop_zero_columns(df, rule_column):
    if df.shape[1] <= 1:
        return df
    kw_part = df.drop(columns=[rule_column])
    col_sums = kw_part.sum(axis=0)
    keep = col_sums[col_sums > 0].index
    dropped = set(kw_part.columns) - set(keep)
    if dropped:
        print(f"🧹 Dropping {len(dropped)} zero-occurrence keywords: {sorted(dropped)[:5]}{'...' if len(dropped) > 5 else ''}")
    return df[[rule_column] + list(keep)]

df_all_clean   = drop_zero_columns(df_all, rule_col)
df_rules_clean = drop_zero_columns(df_rules, rule_col)

# === WRITE CSVs ===
df_all_clean.to_csv(OUTPUT_All_Guidelines_File, index=False)
df_rules_clean.to_csv(OUTPUT_Only_Rules_File, index=False)

print("✅ Keyword binary matrix + splitting complete!")
print(f" - All guidelines CSV saved to: {OUTPUT_All_Guidelines_File}  ({len(df_all_clean)} rows, {len(df_all_clean.columns)-1} keywords)")
print(f" - Only rules CSV saved to:     {OUTPUT_Only_Rules_File}  ({len(df_rules_clean)} rows, {len(df_rules_clean.columns)-1} keywords)")
