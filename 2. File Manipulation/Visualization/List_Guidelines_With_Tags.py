import pandas as pd
import os

# ----------------------------
# CONFIG
# ----------------------------

# Point this to the tag data file you want to use:
# (e.g. Only_Rules or All_Guidelines)
INPUT_FILE = "../Output/Phase 1/Extracted_Tags_All_Guidelines.csv"
OUTPUT_DIR = "../Output/Visualization/List_Guidelines_With_Tags/Phase_1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(OUTPUT_DIR, "Rule_Tags_List.csv")

# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    print(f"🔹 Reading tag data from: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE, sep=None, engine="python")

    if df.shape[1] < 2:
        raise ValueError("Tag data file must have at least one rule code column and one tag column.")

    rule_col = df.columns[0]
    tag_cols = df.columns[1:]  # all remaining columns are tags (0/1)

    # Ensure numeric 0/1
    df[tag_cols] = df[tag_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    rows_out = []

    for _, row in df.iterrows():
        rule_code = row[rule_col]
        # tags where value == 1
        active_tags = [tag for tag in tag_cols if row[tag] == 1]
        rows_out.append([rule_code] + active_tags)

    # Determine max number of tags in any row to build header
    max_tags = max(len(r) - 1 for r in rows_out) if rows_out else 0
    columns = ["Rule code"] + [f"Tag {i}" for i in range(1, max_tags + 1)]

    df_out = pd.DataFrame(rows_out, columns=columns)

    df_out.to_csv(OUTPUT_FILE, index=False)
    print(f"✅ Rule→tags list saved to: {OUTPUT_FILE}")
