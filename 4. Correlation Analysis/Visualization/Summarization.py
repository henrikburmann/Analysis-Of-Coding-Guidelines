import os
import glob
from pathlib import Path
import re

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# -----------------------------------
# CONFIG / PATHS
# -----------------------------------

# Directory containing this script
SCRIPT_DIR = Path(__file__).resolve().parent

# Project root: go up one level from "4. Correlation Analysis/Visualization"
PROJECT_ROOT = SCRIPT_DIR.parents[1]

def P(*parts) -> str:
    """Helper to build absolute paths from project root."""
    return str(PROJECT_ROOT.joinpath(*parts))

# Correlation result Excel files (same as heatmap generator)
P1_CORR_DIR = P("4. Correlation Analysis", "Output", "Correlation_Results", "Phase 1")
P2_CORR_DIR = P("4. Correlation Analysis", "Output", "Correlation_Results", "Phase 2")

# Cluster CSVs (same locations as heatmap generator)
P1_CLUSTER_DIR = P("3. Clustering", "Output", "Clusters", "Phase 1")
P2_CLUSTER_DIR = P("3. Clustering", "Output", "Clusters", "Phase 2")

# Where to save summaries + plots
SUMMARY_BASE_DIR = P("4. Correlation Analysis", "Output", "Summaries_Sorted")

# Thresholds (should match heatmap generator)
ALPHA = 0.05
MIN_ABS_CORR_FOR_ENTITY = 0.10


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# -----------------------------------
# COLOR MAP (SAME AS HEATMAP GENERATOR)
# -----------------------------------

def get_diverging_cmap_and_norm():
    """
    Same boundaries and colors as in the heatmap generator.
    """
    boundaries = [-1.00, -0.50, -0.30, -0.10,
                   0.10,  0.30,  0.50,  1.00]

    cmap = ListedColormap([
        "#003f8c",  # <= -0.50 dark blue
        "#4d88c7",  # -0.50 to -0.30 medium blue
        "#9fc4e6",  # -0.30 to -0.10 light blue
        "#f0f0f0",  # -0.10 to +0.10 neutral
        "#ffb3b3",  # +0.10 to +0.30 light red
        "#ff6666",  # +0.30 to +0.50 medium red
        "#cc0000",  # > +0.50 dark red
    ])

    norm = BoundaryNorm(boundaries, cmap.N)
    return cmap, norm


def sanitize_filename(s: str) -> str:
    """
    Make a safe filename from an Outcome name: only keep letters, digits, _ and -.
    """
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(s))


# -----------------------------------
# HELPERS (aligned with heatmap script)
# -----------------------------------

def parse_scope_and_cluster_set(base_name: str):
    """
    Parse scope and cluster_set from correlation result filename base.
    Example base_name: 'Correlation_Results_P1_Only_Rules_Min2'
        -> scope='Only_Rules', cluster_set='Min2'
    """
    parts = base_name.split("_")
    if len(parts) < 6:
        raise ValueError(f"Unexpected base name format: {base_name}")
    cluster_set = parts[-1]
    scope = "_".join(parts[3:-1])
    return scope, cluster_set


def load_cluster_assignments(kind: str, scope: str, cluster_set: str) -> tuple[pd.DataFrame, str]:
    """
    Load cluster assignments and return:
      (df_clusters, entity_col_name)

    df_clusters has columns [entity_col_name, 'Cluster'].
    Only Min2 cluster sets are expected here.
    """
    if kind == "P1":
        cluster_dir = P1_CLUSTER_DIR
        fname = f"Clusters_P1_{scope}_{cluster_set}.csv"
        entity_col = "Phase 1"
    else:
        cluster_dir = P2_CLUSTER_DIR
        fname = f"Clusters_P2_{scope}_{cluster_set}.csv"
        entity_col = "Phase 2"

    path = os.path.join(cluster_dir, fname)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Cluster file not found: {path}")

    df = pd.read_csv(path, sep=None, engine="python")
    if entity_col not in df.columns or "Cluster" not in df.columns:
        raise ValueError(f"Cluster file {path} must contain '{entity_col}' and 'Cluster' columns.")

    return df[[entity_col, "Cluster"]].copy(), entity_col


# -----------------------------------
# PLOTTING: BAR DIAGRAM PER META VARIABLE
# -----------------------------------

def plot_bars_for_outcome(df_outcome: pd.DataFrame,
                          outcome_name: str,
                          entity_col: str,
                          out_dir: str,
                          base_name: str,
                          kind: str,
                          scope: str):
    """
    Create a horizontal bar chart for one Outcome, showing all feature descriptors
    (entities) that meet the significance/correlation thresholds.

    - x-axis: correlation value
    - y-axis: descriptor names (prefixed with cluster)
    - bars sorted by Cluster (ascending), then Correlation (descending)
    - bar colors: same colormap + thresholds as heatmap
    """
    if df_outcome.empty:
        return

    cmap, norm = get_diverging_cmap_and_norm()

    # Ensure Cluster is numeric for sorting
    df_plot = df_outcome.copy()
    df_plot["Cluster"] = pd.to_numeric(df_plot["Cluster"], errors="coerce")

    # Sort by Cluster ascending, then Correlation descending
    df_plot = df_plot.sort_values(["Cluster", "Correlation"],
                                  ascending=[True, False])
    
    # Reverse order so smallest cluster appears at top visually
    df_plot = df_plot.iloc[::-1]

    x = df_plot["Correlation"].to_numpy()
    clusters = df_plot["Cluster"].astype(int).to_list()
    descriptors = df_plot[entity_col].astype(str).to_list()

    # Label shows cluster + descriptor, e.g. "C7: some tag"
    labels = [f"C{c}: {d}" for c, d in zip(clusters, descriptors)]
    colors = [cmap(norm(v)) for v in x]
    y_pos = np.arange(len(x))

    plt.figure(
        figsize=(
            max(6, 0.35 * len(labels)),  # width grows with number of bars
            max(4, 0.4 * len(labels)),   # height grows with number of bars
        )
    )
    ax = plt.gca()

    ax.barh(y_pos, x, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Correlation value")

    # Determine Set label for specific outcomes
    set_label = ""
    if outcome_name in ["Program semantics needed", "Tools listed"]:
        if scope == "All_Guidelines":
            set_label = " - Set A"
        elif scope == "Only_Rules":
            set_label = " - Set B"

    ax.set_title(f"{kind} - {outcome_name}{set_label}")

    plt.tight_layout()

    safe_outcome = sanitize_filename(outcome_name)
    fname = f"{base_name}_{kind}_Outcome_{safe_outcome}_Bars.png"
    out_path = os.path.join(out_dir, fname)
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"   📊 Saved bar diagram for Outcome '{outcome_name}' → {out_path}")



# -----------------------------------
# CORE: PROCESS ONE CORRELATION FILE
# -----------------------------------

def summarize_for_file(excel_path: str, kind: str):
    """
    For a single correlation result Excel file (P1 or P2, Min2 only),
    create a summary Excel with:

      1) Per Outcome: all descriptors with |corr|>0.10 & p<0.05 + cluster.
      2) Per Outcome: count of such descriptors.
      3) Global: number of descriptors with at least one such correlation.

    And for each Outcome with at least one such descriptor, create a
    horizontal bar chart (same colors as heatmap, x-axis 'Correlation value').

    Only descriptors that have a cluster (i.e., Min2 descriptors) are included.
    """
    print(f"\n=== Summarizing correlations for: {excel_path} ({kind}) ===")
    base_name = os.path.splitext(os.path.basename(excel_path))[0]

    # Output dir + summary filename
    out_dir = os.path.join(SUMMARY_BASE_DIR, kind)
    ensure_dir(out_dir)
    summary_path = os.path.join(out_dir, f"{base_name}_Summary.xlsx")

    # Subdir for bar plots for this file
    plot_dir = os.path.join(out_dir, f"{base_name}_Outcome_Barplots")
    ensure_dir(plot_dir)

    # Scope + cluster_set to find appropriate cluster file
    scope, cluster_set = parse_scope_and_cluster_set(base_name)

    # We only care about Min2; should be enforced by file pattern, but assert for safety.
    if cluster_set != "Min2":
        print(f"⚠️ Skipping {excel_path} because cluster_set != 'Min2' ({cluster_set}).")
        return

    xls = pd.ExcelFile(excel_path)

    # Decide entity column + sheet names, consistent with heatmap generator
    if kind == "P1":
        entity_col = "Phase 1"
        phi_sheet = "Phase_1_Phi"
        spear_sheet = "Phase_1_Spearman"
    else:
        entity_col = "Phase 2"
        phi_sheet = "Phase_2_Phi"
        spear_sheet = "Phase_2_Spearman"

    # ---- Load entity-level correlations (phi + spearman) ----
    df_entity_all: list[pd.DataFrame] = []

    if phi_sheet in xls.sheet_names:
        df_phi = pd.read_excel(xls, sheet_name=phi_sheet)
        if entity_col in df_phi.columns:
            df_entity_all.append(df_phi[["Outcome", entity_col, "Correlation", "P_value"]])
        else:
            print(f"⚠️ Column '{entity_col}' not found in sheet '{phi_sheet}' of {excel_path}")
    else:
        print(f"⚠️ Sheet '{phi_sheet}' not found in {excel_path}")

    if spear_sheet in xls.sheet_names:
        df_spear = pd.read_excel(xls, sheet_name=spear_sheet)
        if not df_spear.empty and entity_col in df_spear.columns:
            df_entity_all.append(df_spear[["Outcome", entity_col, "Correlation", "P_value"]])
        else:
            print(f"⚠️ No data or '{entity_col}' column missing in sheet '{spear_sheet}' of {excel_path}")
    else:
        print(f"⚠️ Sheet '{spear_sheet}' not found in {excel_path}")

    if not df_entity_all:
        print(f"⚠️ No entity-level data found for {excel_path}; skipping.")
        return

    df_entity_merged = pd.concat(df_entity_all, ignore_index=True)

    # ---- Load cluster assignments (Min2) and merge cluster info ----
    try:
        df_clusters, cluster_entity_col = load_cluster_assignments(kind, scope, cluster_set)
    except Exception as e:
        print(f"⚠️ Could not load cluster assignments for {base_name}: {e}")
        print("⚠️ Skipping this file because we cannot ensure Min2 descriptors only.")
        return

    df_entity_merged = df_entity_merged.merge(
        df_clusters,
        left_on=entity_col,
        right_on=cluster_entity_col,
        how="left"
    )

    # Drop duplicate merge key if needed
    if cluster_entity_col != entity_col and cluster_entity_col in df_entity_merged.columns:
        df_entity_merged.drop(columns=[cluster_entity_col], inplace=True)

    # Only keep rows where a valid Cluster exists
    # -> guarantees descriptors are from the Min2 clustering set
    df_entity_merged = df_entity_merged.dropna(subset=["Cluster"])

    if df_entity_merged.empty:
        print(f"⚠️ After restricting to Min2 clusters, no descriptors remain for {excel_path}.")
        with pd.ExcelWriter(summary_path) as writer:
            pd.DataFrame().to_excel(writer, sheet_name="Per_Outcome_Details", index=False)
            pd.DataFrame().to_excel(writer, sheet_name="Per_Outcome_Counts", index=False)
            pd.DataFrame(
                [{"Total_descriptors_with_at_least_one_sig_corr": 0}]
            ).to_excel(writer, sheet_name="Global_Summary", index=False)
        print(f"✅ Empty summary written (no Min2 descriptors): {summary_path}")
        return

    # ---- Apply thresholds: |corr| > MIN_ABS_CORR_FOR_ENTITY and p < ALPHA ----
    cond = (df_entity_merged["Correlation"].abs() > MIN_ABS_CORR_FOR_ENTITY) & \
           (df_entity_merged["P_value"] < ALPHA)
    df_sig = df_entity_merged.loc[cond].copy()

    if df_sig.empty:
        print(f"⚠️ No significant Min2 descriptor correlations found for {excel_path} with current thresholds.")
        with pd.ExcelWriter(summary_path) as writer:
            pd.DataFrame().to_excel(writer, sheet_name="Per_Outcome_Details", index=False)
            pd.DataFrame().to_excel(writer, sheet_name="Per_Outcome_Counts", index=False)
            pd.DataFrame(
                [{"Total_descriptors_with_at_least_one_sig_corr": 0}]
            ).to_excel(writer, sheet_name="Global_Summary", index=False)
        print(f"✅ Empty summary written: {summary_path}")
        return

    # 1) Per meta variable: list all descriptors with cluster + correlations
    df_details = df_sig[["Outcome", entity_col, "Cluster", "Correlation", "P_value"]].copy()
    df_details.sort_values(by=["Outcome", "Correlation"], ascending=[True, False], inplace=True)

    # 2) Per meta variable: count of descriptors meeting the condition (distinct descriptors)
    df_counts = (
        df_sig.groupby("Outcome")[entity_col]
        .nunique()
        .reset_index(name="N_descriptors_sig")
    )

    # 3) Global: number of distinct descriptors with at least one such correlation
    total_descriptors = df_sig[entity_col].nunique()
    df_global = pd.DataFrame(
        [{"Total_descriptors_with_at_least_one_sig_corr": total_descriptors}]
    )

    # ---- Write summary workbook ----
    with pd.ExcelWriter(summary_path) as writer:
        df_details.to_excel(writer, sheet_name="Per_Outcome_Details", index=False)
        df_counts.to_excel(writer, sheet_name="Per_Outcome_Counts", index=False)
        df_global.to_excel(writer, sheet_name="Global_Summary", index=False)

    print(f"✅ Summary written: {summary_path}")

    # ---- Create bar diagrams per Outcome ----
    for outcome_name, df_outcome in df_sig.groupby("Outcome"):
        plot_bars_for_outcome(
            df_outcome=df_outcome,
            outcome_name=outcome_name,
            entity_col=entity_col,
            out_dir=plot_dir,
            base_name=base_name,
            kind=kind,
            scope=scope,
        )

# -----------------------------------
# MAIN
# -----------------------------------

if __name__ == "__main__":
    print("=== Generating correlation summaries + bar diagrams for Min2 cases (P1 + P2) ===")

    ensure_dir(SUMMARY_BASE_DIR)
    ensure_dir(P1_CORR_DIR)
    ensure_dir(P2_CORR_DIR)

    # Only process Min2 correlation result files
    P1_files = glob.glob(os.path.join(P1_CORR_DIR, "Correlation_Results_P1_*_Min2.xlsx"))
    P2_files = glob.glob(os.path.join(P2_CORR_DIR, "Correlation_Results_P2_*_Min2.xlsx"))

    print(f"Found {len(P1_files)} P1 Min2 correlation files.")
    for f in P1_files:
        summarize_for_file(f, kind="P1")

    print(f"\nFound {len(P2_files)} P2 Min2 correlation files.")
    for f in P2_files:
        summarize_for_file(f, kind="P2")

    print("\n✅ All Min2 summaries and bar diagrams generated.")
