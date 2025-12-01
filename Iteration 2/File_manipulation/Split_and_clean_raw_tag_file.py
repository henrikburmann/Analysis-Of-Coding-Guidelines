import pandas as pd
import re
import os

# === CONFIG ===
input_file = "./Iteration 2/Input_files/Guidelines_Raw.csv"
split_marker = "R00 - 50"  # first rule of recommendations

rules_binary_output = "./Iteration 2/Input_files/Tags_rules_binary.csv"
all_guidelines_binary_output = "./Iteration 2/Input_files/Tags_all_guidelines_binary.csv"
recs_binary_output = "./Iteration 2/Input_files/Tags_recommendations_binary.csv"

os.makedirs(os.path.dirname(rules_binary_output), exist_ok=True)

# === READ CSV ===
df = pd.read_csv(input_file, dtype=str)

# Ensure we’re looking in the first column (rule codes)
first_col = df.columns[0]

# --- Fix Rule-code column (undo Excel “date” conversions) -----------------
month_map = {
    "Jan": "01","Feb": "02","Mar": "03","Apr": "04",
    "May": "05","Jun": "06","Jul": "07","Aug": "08",
    "Sep": "09","Oct": "10","Nov": "11","Dec": "12"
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

# --- ADD / UPDATE PRIORITY LEVEL COLUMN -----------------------------------
# We assume a column named "Priority" exists
if "Priority" in df.columns:
    # Convert Priority to numeric for range checks
    df["Priority"] = pd.to_numeric(df["Priority"], errors="coerce")

    def map_priority_level(p):
        if pd.isna(p):
            return ""
        if 1 <= p <= 4:
            return 1
        elif 5 <= p <= 9:
            return 2
        elif 10 <= p <= 27:
            return 3
        return ""

    # Create or overwrite "Priority Level" with the mapped values
    df["Priority Level"] = df["Priority"].apply(map_priority_level)

# --- Convert booleans / empties to 1–0 ------------------------------------
# Protect non-binary meta columns from conversion
protected_cols = {"severity", "likelihood", "priority", "priority level"}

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

# --- SPLIT RULES vs RECOMMENDATIONS ---------------------------------------
marker_index = df[df[first_col].astype(str).str.strip() == split_marker].index

if len(marker_index) == 0:
    raise ValueError(f"Rule code '{split_marker}' not found in column '{first_col}'")

split_row = marker_index[0]

df_rules = df.iloc[:split_row].copy()
df_recs = df.iloc[split_row:].copy()

# --- 1) RULES ONLY (full meta, including non-binary + Repairable) ---------
df_rules.to_csv(rules_binary_output, index=False)

# --- Columns to remove for outputs 2 & 3 ----------------------------------
# Risk assessment meta variables 
cols_to_drop_common = []
for col in df.columns:
    lc = col.strip().lower()
    if lc in {"severity", "likelihood", "priority", "priority level", "detectable", "repairable"}:
        cols_to_drop_common.append(col)

# --- 2) ALL GUIDELINES, drop non-binary meta + Repairable -----------------
df_all_reduced = df.drop(columns=cols_to_drop_common, errors="ignore")
df_all_reduced.to_csv(all_guidelines_binary_output, index=False)

# --- 3) RECOMMENDATIONS ONLY, drop non-binary meta + Repairable -----------
df_recs_reduced = df_recs.drop(columns=cols_to_drop_common, errors="ignore")
df_recs_reduced.to_csv(recs_binary_output, index=False)

# --- DONE ------------------------------------------------------------------
print("✅ Processing complete!")
print(f" - Rules (full meta) saved to: {rules_binary_output}  ({len(df_rules)} rows)")
print(f" - All guidelines (binary meta only, no Repairable) saved to: {all_guidelines_binary_output}  ({len(df)} rows)")
print(f" - Recommendations only (binary meta only, no Repairable) saved to: {recs_binary_output}  ({len(df_recs)} rows)")
