import pandas as pd
import re
import os

# === CONFIG ===
input_file = "../1. Feature Descriptor Extraction/Output/Raw_Tags_Phase_1.csv"
split_marker = "R00 - 50"  # first guideline of recommendations

rules_output = "Output/Phase 1/Extracted_Tags_Only_Rules.csv"
all_guidelines_output = "Output/Phase 1/Extracted_Tags_All_Guidelines.csv"
metavaiables_output = "Output/Metavariables/Metavariables.csv"

os.makedirs(os.path.dirname(rules_output), exist_ok=True)
os.makedirs(os.path.dirname(all_guidelines_output), exist_ok=True)
os.makedirs(os.path.dirname(metavaiables_output), exist_ok=True)

# === READ CSV ===
df = pd.read_csv(input_file, dtype=str)

# Ensure we’re looking in the first column (rule codes)
first_col = df.columns[0]

# --- Fix Rule-code column (undo Excel “date” conversions) -----------------
month_map = {
    "Jan": "01", "Feb": "02", "Mar": "03", "Apr": "04",
    "May": "05", "Jun": "06", "Jul": "07", "Aug": "08",
    "Sep": "09", "Oct": "10", "Nov": "11", "Dec": "12"
}

def fix_rule_code(v):
    if pd.isna(v):
        return ""
    s = str(v).strip()

    # 01-Jan  -> 01 - 01
    m = re.match(r"^(\d{1,2})[-\s]?([A-Za-z]{3})$", s)
    if m:
        d, mon = m.groups()
        return f"{int(month_map.get(mon.capitalize(), '00')):02d} - {int(d):02d}"

    # Mar-13  -> 03 - 13
    m = re.match(r"^([A-Za-z]{3})[-\s]?(\d{1,2})$", s)
    if m:
        mon, d = m.groups()
        return f"{int(month_map.get(mon.capitalize(), '00')):02d} - {int(d):02d}"

    # Already OK → leave unchanged
    return s

df[first_col] = df[first_col].apply(fix_rule_code)


# --- Convert booleans / empties to 1–0 ------------------------------------
# Protect non-binary meta columns from conversion
protected_cols = {"severity", "likelihood", "priority"}

def to_code(v):
    t = str(v).strip().lower()
    if t in ("true", "yes", "y", "1"):
        return 1
    if t in ("false", "no", "n", "0"):
        return 0
    # Everything else (empty, other text) becomes 0
    return 0

for c in df.columns[1:]:  # skip rule code
    if c.strip().lower() in protected_cols:
        continue
    df[c] = df[c].apply(to_code)

# --- Identify metavariable columns: columns 2–8 (1-based) -----------------
# That is, df.columns[1] through df.columns[7] (0-based, if they exist)
meta_cols = list(df.columns[1:8])

# Metavariables file: Rule code + columns 2–8
meta_df = df[[first_col] + meta_cols].copy()
meta_df.to_csv(metavaiables_output, index=False)

# --- SPLIT RULES vs RECOMMENDATIONS ---------------------------------------
marker_index = df[df[first_col].astype(str).str.strip() == split_marker].index

if len(marker_index) == 0:
    raise ValueError(f"Rule code '{split_marker}' not found in column '{first_col}'")

split_row = marker_index[0]

df_rules = df.iloc[:split_row].copy()
df_guidelines = df.copy()

# --- DROP METAVARIABLES FROM RULES & RECOMMENDATIONS ----------------------
df_rules_reduced = df_rules.drop(columns=meta_cols, errors="ignore")
df_recs_reduced = df_guidelines.drop(columns=meta_cols, errors="ignore")

# --- REMOVE ZERO-OCCURRENCE TAGS PER FILE ---------------------------------
def drop_zero_tag_columns(df, rule_column):
    """
    Remove tag columns (all except rule_column) whose sum == 0 in this subset.
    """
    if df.shape[1] <= 1:
        return df
    tag_part = df.drop(columns=[rule_column])
    col_sums = tag_part.sum(axis=0)
    keep = col_sums[col_sums > 0].index
    dropped = set(tag_part.columns) - set(keep)
    if dropped:
        print(f"🧹 Dropping {len(dropped)} zero-occurrence tags: {sorted(dropped)[:5]}{'...' if len(dropped) > 5 else ''}")
    return df[[rule_column] + list(keep)]

df_rules_final = drop_zero_tag_columns(df_rules_reduced, first_col)
df_recs_final  = drop_zero_tag_columns(df_recs_reduced, first_col)

# --- SAVE OUTPUTS ---------------------------------------------------------
# 1) RULES: rows before split_marker, without metavariables and zero-occurrence tags
df_rules_final.to_csv(rules_output, index=False)

# 2) ALL GUIDELINES: all rows, without metavariables and zero-occurrence tags
df_recs_final.to_csv(all_guidelines_output, index=False)

# --- DONE ------------------------------------------------------------------
print("✅ Processing complete!")
print(f" - Rules (without metavariables, no zero-occurrence tags) saved to: {rules_output}  ({len(df_rules_final)} rows, {len(df_rules_final.columns)-1} tags)")
print(f" - All guidelines (without metavariables, no zero-occurrence tags) saved to: {all_guidelines_output}  ({len(df_recs_final)} rows, {len(df_recs_final.columns)-1} tags)")
print(f" - Metavariables (rule code + columns 2–8) saved to: {metavaiables_output}  ({len(meta_df)} rows)")
