import pandas as pd

# Load CSV
df = pd.read_csv("PerRuleTags.csv", dtype={'Rule code': str})
df = df.fillna("False")

# Rule codes
rule_codes = df.iloc[:, 0]

# Tags matrix (True/False to 1/0)
tags_bin = df.iloc[:, 1:].astype(str).apply(
    lambda col: col.str.strip().str.lower().isin(["true", "1"]),
    axis=0
)

tag_names = tags_bin.columns

# Collect rows
rows = []
for idx, rule in enumerate(rule_codes):
    true_tags = tag_names[tags_bin.iloc[idx].values]
    row = [rule] + list(true_tags)
    rows.append(row)

# Convert to DataFrame (jagged -> fill with empty cells)
max_len = max(len(r) for r in rows)
for i in range(len(rows)):
    rows[i] += [""] * (max_len - len(rows[i]))

out = pd.DataFrame(rows)

# Rename columns
out.columns = ["Rule code"] + [f"Tag{i}" for i in range(1, max_len)]

# Save to Excel
out.to_excel("RulesWithTags.xlsx", index=False)
print("✅ Exported rules with tags to RulesWithTags.xlsx")
