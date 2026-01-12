import pandas as pd
import numpy as np

# === CONFIG ===
INPUT_FILE = "../Output/Extracted_Tags.csv"
OUTPUT_MISMATCHES = "../Output/Priority_mismatches.csv"

# === LOAD DATA ===
df = pd.read_csv(INPUT_FILE)

# Ensure numeric conversion
num_cols = ["Severity", "Likelihood", "Detectable", "Repairable", "Priority"]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

# === SPLIT BY RULE CODE ===
CUTOFF = "R00 - 50"   # anything >= this should have ALL null values

df["Check_group"] = df["Rule code"] < CUTOFF   # True = normal priority rules

# === REMEDIATION CALC (only applies to upper rules) ===
def remediation(row):
    det = row["Detectable"]
    rep = row["Repairable"]
    if det == 0 and rep == 0:
        return 1
    elif det == 1 and rep == 1:
        return 3
    else:
        return 2

df.loc[df["Check_group"], "Remediation_calc"] = df[df["Check_group"]].apply(remediation, axis=1)
df.loc[df["Check_group"], "Priority_calc"] = (
    df["Severity"] * df["Likelihood"] * df["Remediation_calc"]
)

# === CHECK GROUP 1 (normal rules) ===
df.loc[df["Check_group"], "Priority_match"] = (
    df["Priority_calc"] == df["Priority"]
)

# === CHECK GROUP 2 (R00-50 and below) ===
# These must have all NULL/NaN/False/zero values
null_cols = ["Severity", "Likelihood", "Detectable", "Repairable"]

def all_null_zero(row):
    for c in null_cols:
        val = row[c]
        if pd.isna(val) or val == 0 or val is False:
            continue
        return False
    return True

df.loc[~df["Check_group"], "Priority_match"] = df[~df["Check_group"]].apply(all_null_zero, axis=1)

# === SUMMARY ===
total = len(df)
matches = df["Priority_match"].sum()
mismatches = total - matches

print(f"Total guidelines: {total}")
print(f"Matching Priority checks: {matches}")
print(f"MISMATCHES: {mismatches}")

# === EXPORT MISMATCHES ===
if mismatches > 0:
    mismatches_df = df[~df["Priority_match"]].copy()
    mismatches_df.to_csv(OUTPUT_MISMATCHES, index=False)
    print(f"⚠️ Saved mismatching rows to: {OUTPUT_MISMATCHES}")
else:
    print("✅ All checks passed")
