import pandas as pd
import os

# === CONFIG ===
INPUT_FILE = "../Input_files/Tags_all_rules_and_recommendations_binary.csv"
OUTPUT_FILE = "Rules_with_tags.xlsx"
OUTPUT_DIR = "../Results/All_Rules_And_Recs/Analysis/Rules_with_tags"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    # --- Load data ---
    df = pd.read_csv(INPUT_FILE, sep=None, engine="python")

    # Identify columns
    rule_col = df.columns[0]      # Rule ID / name
    meta_cols = df.columns[1:4]   # Optional meta columns (ignored for now)
    tag_cols = df.columns[4:]     # Tag columns

    # Convert tag columns to numeric 0/1
    df[tag_cols] = df[tag_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    # --- Collect tag lists per rule ---
    results = []
    num_tags_per_rule = []

    for _, row in df.iterrows():
        rule = row[rule_col]
        active_tags = [tag for tag in tag_cols if row[tag] == 1]
        num_tags_per_rule.append(len(active_tags))
        # Create dictionary with rule and its tags in separate columns
        row_data = {"Rule": rule}
        for i, tag in enumerate(active_tags):
            row_data[f"Tag_{i+1}"] = tag
        results.append(row_data)

    # Convert to DataFrame
    out_df = pd.DataFrame(results)

    # --- Compute average number of tags per rule ---
    avg_tags = round(sum(num_tags_per_rule) / len(num_tags_per_rule), 2)

    # --- Add two bottom cells with the average ---
    # We'll create a small DataFrame with two cells and append it below the main one
    avg_row = pd.DataFrame({"Rule": ["Average number of tags:"], "Tag_1": [avg_tags]})
    out_df = pd.concat([out_df, avg_row], ignore_index=True)

    # --- Save to Excel ---
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    out_df.to_excel(out_path, index=False)

    print(f"✅ Saved {len(df)} rules to '{out_path}'")
    print(f"📊 Average number of tags per rule: {avg_tags:.2f}")

if __name__ == "__main__":
    main()