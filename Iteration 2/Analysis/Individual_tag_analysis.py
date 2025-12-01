import pandas as pd
import os

# === CONFIG ===
INPUT_FILE = "../Input_files/Tags_rules_binary.csv"
OUTPUT_FILE = "Tag_detection_rates.xlsx"
pathname = "../Results/Indiviual_tags"

# Create output folder if it doesn’t exist
os.makedirs(pathname, exist_ok=True)

def main():
    # Read CSV (auto-detect delimiter)
    df = pd.read_csv(INPUT_FILE, sep=None, engine="python")

    # --- Identify column groups ---
    rule_col = df.columns[0]          # First column = rule identifier
    meta_cols = df.columns[1:4]       # Columns B–D = meta variables
    tag_cols = df.columns[4:]         # Columns E→end = tags

    # --- Convert relevant columns to numeric (in case they are strings) ---
    df[meta_cols] = df[meta_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    df[tag_cols] = df[tag_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    # Rename meta columns for clarity
    df.rename(columns={
        meta_cols[0]: "Not detectable",
        meta_cols[1]: "Tools listed",
        meta_cols[2]: "Program semantics needed"
    }, inplace=True)

    # --- Compute detection rates per tag ---
    results = []
    for tag in tag_cols:
        mask = df[tag] == 1   # Rules that include this tag
        occurrences = int(mask.sum())
        if occurrences == 0:
            continue

        nd_rate = float(df.loc[mask, "Not detectable"].mean())
        tl_rate = float(df.loc[mask, "Tools listed"].mean())
        psn_rate = float(df.loc[mask, "Program semantics needed"].mean())

        results.append({
            "Tag": tag,
            "Occurrences": occurrences,
            "Not detectable rate": round(nd_rate, 3),
            "Tools listed rate": round(tl_rate, 3),
            "Program semantics needed rate": round(psn_rate, 3)
        })

    # --- Save results ---
    out_df = pd.DataFrame(results).sort_values("Tag")
    out_path = os.path.join(pathname, OUTPUT_FILE)
    out_df.to_excel(out_path, index=False)

    print(f"✅ Wrote {len(out_df)} tags to '{out_path}'")

if __name__ == "__main__":
    main()
