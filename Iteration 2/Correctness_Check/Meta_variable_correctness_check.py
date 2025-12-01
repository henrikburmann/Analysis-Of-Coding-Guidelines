import pandas as pd

# === CONFIG ===
INPUT_FILE = "../Input_files/Tags_rules_binary.csv"   # adjust path as needed
OUTPUT_MISMATCHES = "../Results/Priority_mismatches.csv"

# === LOAD DATA ===
df = pd.read_csv(INPUT_FILE)

# Make sure the relevant columns are numeric
num_cols = ["Severity", "Likelihood", "Detectable", "Repairable", "Priority"]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

# === COMPUTE REMEDIATION SCORE ===
# Remediation:
# 1 if Detectable == 0 and Repairable == 0
# 2 if exactly one of them is 1
# 3 if both are 1
def remediation(row):
    det = row["Detectable"]
    rep = row["Repairable"]
    if det == 0 and rep == 0:
        return 1
    elif det == 1 and rep == 1:
        return 3
    else:
        return 2

df["Remediation_calc"] = df.apply(remediation, axis=1)

# === COMPUTE PRIORITY FROM FORMULA ===
df["Priority_calc"] = df["Severity"] * df["Likelihood"] * df["Remediation_calc"]

# === CHECK EQUALITY ===
df["Priority_match"] = df["Priority_calc"] == df["Priority"]

# Print summary
total = len(df)
matches = df["Priority_match"].sum()
mismatches = total - matches

print(f"Total guidelines: {total}")
print(f"Matching Priority values: {matches}")
print(f"MISMATCHES: {mismatches}")

# Save mismatching rows for inspection
if mismatches > 0:
    mismatches_df = df[~df["Priority_match"]].copy()
    mismatches_df.to_csv(OUTPUT_MISMATCHES, index=False)
    print(f"⚠️ Saved mismatching rows to: {OUTPUT_MISMATCHES}")
else:
    print("✅ All rows have Priority = Severity * Likelihood * Remediation")
