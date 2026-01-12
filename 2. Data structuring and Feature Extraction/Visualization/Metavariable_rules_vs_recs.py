import pandas as pd
from pathlib import Path

# Adjust if needed
METAVARS_FILE = Path("../Output/Metavariables/Metavariables.csv")

def pct_true(df: pd.DataFrame, col: str) -> tuple[int, int, float]:
    df2 = df.dropna(subset=[col]).copy()
    total = len(df2)
    true_n = int((df2[col].astype(int) == 1).sum())
    pct = (true_n / total * 100.0) if total else float("nan")
    return true_n, total, pct

def main():
    df = pd.read_csv(METAVARS_FILE, sep=None, engine="python")

    # Ensure expected columns exist
    needed = {"Rule code", "Program semantics needed", "Tools listed"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {METAVARS_FILE}: {missing}")

    # Rules = everything NOT starting with 'R'
    is_recommendation = df["Rule code"].astype(str).str.startswith("R")
    df_rules = df[~is_recommendation].copy()
    df_recs = df[is_recommendation].copy()

    print(f"Total rows: {len(df)}")
    print(f"Rules: {len(df_rules)}")
    print(f"Recommendations: {len(df_recs)}")
    print()

    for col in ["Program semantics needed", "Tools listed"]:
        r_true, r_total, r_pct = pct_true(df_rules, col)
        c_true, c_total, c_pct = pct_true(df_recs, col)

        print(f"{col}")
        print(f"  Rules:           {r_true}/{r_total} = {r_pct:.1f}%")
        print(f"  Recommendations: {c_true}/{c_total} = {c_pct:.1f}%")
        print()

if __name__ == "__main__":
    main()
