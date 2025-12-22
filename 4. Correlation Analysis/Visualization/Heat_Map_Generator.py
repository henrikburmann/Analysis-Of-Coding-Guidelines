import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    import seaborn as sns
except ImportError:
    raise ImportError("Please install seaborn: pip install seaborn")

from matplotlib.colors import ListedColormap, BoundaryNorm
import textwrap
import re

# -----------------------------------
# CONFIG
# -----------------------------------

from pathlib import Path

# -----------------------------------
# PATH ROOTING (robust)
# -----------------------------------

# Directory containing *this* script (Heat_Map_Generator.py)
SCRIPT_DIR = Path(__file__).resolve().parent

# Project root: go up from "4. Correlation Analysis/Visualization" to the repo root.
# Adjust the number of parents if your folder nesting differs.
PROJECT_ROOT = SCRIPT_DIR.parents[1]  # Visualization -> 4. Correlation Analysis -> (project root)

# Helper to build absolute paths from project root
def P(*parts) -> str:
    return str(PROJECT_ROOT.joinpath(*parts))

# -----------------------------------
# CONFIG (all paths now robust)
# -----------------------------------

# Correlation result Excel files
P1_CORR_DIR = P("4. Correlation Analysis", "Output", "Correlation_Results", "Phase 1")
P2_CORR_DIR = P("4. Correlation Analysis", "Output", "Correlation_Results", "Phase 2")

# Cluster CSVs (from clustering step)
P1_CLUSTER_DIR = P("3. Clustering", "Output", "Clusters", "Phase 1")
P2_CLUSTER_DIR = P("3. Clustering", "Output", "Clusters", "Phase 2")

# Metavariables file to define Outcome order
METAVARS_FILE = P("2. File Manipulation", "Output", "Metavariables", "Metavariables.csv")

# Where to put heatmaps
HEATMAP_BASE_DIR = P("4. Correlation Analysis", "Output", "Visualization", "Heatmaps")

# Max number of entities (tags/keywords) to show per cluster heatmap
MAX_ENTITIES = 50

# Significance threshold
ALPHA = 0.05

# For tags/keywords only: keep entities with at least one |corr| > this AND p < ALPHA
MIN_ABS_CORR_FOR_ENTITY = 0.10

# Global outcome order (filled from METAVARS_FILE)
OUTCOME_ORDER = None

# -----------------------------------
# DISPLAY LABEL OVERRIDES
# -----------------------------------

OUTCOME_LABEL_MAP = {
    "Program semantics needed": "P. S. needed",
}


# -----------------------------------
# UTIL
# -----------------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def wrap_labels(labels, width=12):
    """
    Wrap labels onto multiple lines WITHOUT breaking inside words.
    Breaks at spaces or hyphens.
    Long tokens with no breakpoints fallback to a hard wrap.
    """
    wrapped = []
    for lab in labels:
        if not isinstance(lab, str):
            lab = str(lab)

        lab = OUTCOME_LABEL_MAP.get(lab, lab)   
        # Replace hyphens with hyphen + space to allow wrapping at hyphens
        # but keep the hyphen in the output
        lab_for_wrap = re.sub(r"-", "- ", lab)

        # Soft wrap on spaces/hyphens
        lines = textwrap.wrap(
            lab_for_wrap,
            width=width,
            break_long_words=False,
            break_on_hyphens=True
        )

        # Fallback: if wrap produced nothing, force wrap
        if not lines:
            lines = textwrap.wrap(
                lab,
                width=width,
                break_long_words=True,
                break_on_hyphens=True
            )

        # Clean extra spaces introduced after hyphens
        clean_lines = [re.sub(r"-\s+", "-", ln) for ln in lines]

        wrapped.append("\n".join(clean_lines))

    return wrapped


def get_diverging_cmap_and_norm():
    """Return the custom blue-white-red colormap and norm with your thresholds."""
    boundaries = [-1.00, -0.50, -0.30, -0.10,
                   0.10,  0.30,  0.50,  1.00]

    cmap = ListedColormap([
        "#003f8c",  # <= -0.50 dark blue
        "#4d88c7",  # -0.50 to -0.30 medium blue
        "#9fc4e6",  # -0.30 to -0.10 light blue
        "#f0f0f0",  # -0.10 to +0.10 cold (white/grey)
        "#ffb3b3",  # +0.10 to +0.30 light red
        "#ff6666",  # +0.30 to +0.50 medium red
        "#cc0000",  # > +0.50 dark red
    ])

    norm = BoundaryNorm(boundaries, cmap.N)
    return cmap, norm


def load_outcome_order():
    """
    Load the order of Outcome names from the Metavariables file.
    Assumes first column is rule code and remaining columns are metavariables.
    """
    try:
        meta = pd.read_csv(METAVARS_FILE, sep=None, engine="python")
        cols = list(meta.columns)
        if len(cols) <= 1:
            print(f"⚠️ Metavariables file {METAVARS_FILE} has no meta columns beyond rule code.")
            return None
        # All columns except the first (rule code)
        return cols[1:]
    except Exception as e:
        print(f"⚠️ Could not load metavariable order from {METAVARS_FILE}: {e}")
        return None


def apply_outcome_order(mat: pd.DataFrame) -> pd.DataFrame:
    """
    Reorder the outcome index of mat to follow OUTCOME_ORDER,
    keeping any extra outcomes at the end in their existing order.
    """
    global OUTCOME_ORDER
    if OUTCOME_ORDER is None:
        # no custom order, return unchanged
        return mat

    current = list(mat.index)
    # outcomes that are both in OUTCOME_ORDER and mat.index, in that order
    ordered = [o for o in OUTCOME_ORDER if o in current]
    # any outcomes present in mat but not in OUTCOME_ORDER (e.g., unexpected)
    extra = [o for o in current if o not in ordered]
    new_index = ordered + extra
    return mat.loc[new_index]


# -----------------------------------
# HEATMAP FOR TAGS / KEYWORDS (ENTITY-LEVEL, PER CLUSTER)
# -----------------------------------

def plot_entity_heatmap_for_cluster(
    df_corr: pd.DataFrame,
    entity_col: str,
    value_col: str,
    title: str,
    out_path: str,
):
    """
    For tags/keywords in a *single cluster*:
      - Keep only entities with at least one correlation where
        |corr| > MIN_ABS_CORR_FOR_ENTITY and p < ALPHA.
      - Only color cells where p < ALPHA; others set to 0 (cold).
      - Matrix: Outcome (rows) x Entity (columns).
    """
    required_cols = {"Outcome", entity_col, value_col, "P_value"}
    if not required_cols.issubset(df_corr.columns):
        print(f"⚠️ Missing columns {required_cols} for {title}, skipping.")
        return

    # 1) Pivot correlation and p-values
    corr_mat = df_corr.pivot(index="Outcome", columns=entity_col, values=value_col)
    p_mat = df_corr.pivot(index="Outcome", columns=entity_col, values="P_value")

    if corr_mat.empty:
        print(f"⚠️ Empty correlation matrix for {title}, skipping.")
        return

    # 2) Determine which entities to keep based on at least one strong & significant correlation
    strong_and_sig = (corr_mat.abs() > MIN_ABS_CORR_FOR_ENTITY) & (p_mat < ALPHA)
    keep_mask = strong_and_sig.any(axis=0)

    if not keep_mask.any():
        print(
            f"⚠️ No entities with |corr| > {MIN_ABS_CORR_FOR_ENTITY} and p < {ALPHA} in this cluster for {title}. Skipping."
        )
        return

    kept_entities = keep_mask.index[keep_mask]
    corr_mat = corr_mat.loc[:, kept_entities]
    p_mat = p_mat.loc[:, kept_entities]

    # 3) Optional cap on number of entities
    if len(kept_entities) > MAX_ENTITIES:
        # Rank entities by max |corr| across outcomes
        max_abs = corr_mat.abs().max(axis=0)
        top_entities = max_abs.sort_values(ascending=False).head(MAX_ENTITIES).index
        corr_mat = corr_mat.loc[:, top_entities]
        p_mat = p_mat.loc[:, top_entities]

    # 4) Only color cells where p < ALPHA; others -> 0.0
    mat = corr_mat.astype(float).copy()
    sig_mask = (p_mat < ALPHA) & (~p_mat.isna())
    mat[~sig_mask] = 0.0

    # 4b) Round values to 3 decimals for color mapping
    mat = mat.round(3)

    # 5) Apply fixed Outcome order from metavariables file
    mat = apply_outcome_order(mat)

    # 6) Wrap labels (both axes)
    mat.columns = wrap_labels(mat.columns, width=12)
    mat.index = wrap_labels(mat.index, width=12)

    # 7) Plot
    cmap, norm = get_diverging_cmap_and_norm()

    plt.figure(
        figsize=(
            max(8, mat.shape[1] * 0.3),
            max(4, mat.shape[0] * 0.5),
        )
    )

    ax = sns.heatmap(
        mat,
        cmap=cmap,
        norm=norm,
        linewidths=0.5,
        linecolor="lightgrey",
        cbar_kws={"label": "Correlation"},
        square=False,
    )

    # Force Y-axis labels horizontal only
    for lbl in ax.get_yticklabels():
        lbl.set_rotation(0)
        lbl.set_ha("right")

    plt.title(title)
    # Remove axis labels (self-explanatory)
    plt.xlabel("")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"✅ Saved entity heatmap: {out_path}")


# -----------------------------------
# HEATMAP FOR CLUSTERS (OVERVIEW)
# -----------------------------------

def plot_cluster_heatmap(
    df_corr: pd.DataFrame,
    cluster_col: str,
    value_col: str,
    title: str,
    out_path: str,
):
    """
    For clusters:
      - Show ALL clusters that appear in df_corr (no magnitude filter, no cap).
      - Only color cells where p < ALPHA; others set to 0.0.
      - Matrix: Outcome (rows) x Cluster (columns).
    """
    required_cols = {"Outcome", cluster_col, value_col, "P_value"}
    if not required_cols.issubset(df_corr.columns):
        print(f"⚠️ Missing columns {required_cols} for {title}, skipping cluster heatmap.")
        return

    # 1) Pivot correlation and p-values
    corr_mat = df_corr.pivot(index="Outcome", columns=cluster_col, values=value_col)
    p_mat = df_corr.pivot(index="Outcome", columns=cluster_col, values="P_value")

    if corr_mat.empty:
        print(f"⚠️ Empty cluster correlation matrix for {title}, skipping.")
        return

    # 2) Only color cells where p < ALPHA; others -> 0
    mat = corr_mat.astype(float).copy()
    sig_mask = (p_mat < ALPHA) & (~p_mat.isna())
    mat[~sig_mask] = 0.0

    # 2b) Round values to 3 decimals for color mapping
    mat = mat.round(3)

    # 3) Apply fixed Outcome order from metavariables file
    mat = apply_outcome_order(mat)

    # 4) Wrap labels for readability
    mat.columns = wrap_labels(mat.columns, width=12)
    mat.index = wrap_labels(mat.index, width=12)

    # 5) Plot
    cmap, norm = get_diverging_cmap_and_norm()

    plt.figure(
        figsize=(
            max(10, mat.shape[1] * 0.25),
            max(4, mat.shape[0] * 0.5),
        )
    )

    ax = sns.heatmap(
        mat,
        cmap=cmap,
        norm=norm,
        linewidths=0.5,
        linecolor="lightgrey",
        cbar_kws={"label": "Correlation"},
        square=False,
    )

    # Force Y-axis labels horizontal only
    for lbl in ax.get_yticklabels():
        lbl.set_rotation(0)
        lbl.set_ha("right")

    plt.title(title)
    # Remove axis labels
    plt.xlabel("")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"✅ Saved cluster heatmap: {out_path}")


# -----------------------------------
# HELPERS TO LOAD CLUSTER MAPS
# -----------------------------------

def parse_scope_and_cluster_set(base_name: str):
    parts = base_name.split("_")
    # parts example: ['Correlation', 'Results', 'Tags', 'Only', 'Rules', 'All']
    if len(parts) < 6:
        raise ValueError(f"Unexpected base name format: {base_name}")

    cluster_set = parts[-1]
    scope = "_".join(parts[3:-1])
    return scope, cluster_set


def load_cluster_assignments(kind: str, scope: str, cluster_set: str) -> pd.DataFrame:
    if kind == "P1":
        cluster_dir = P1_CLUSTER_DIR
        fname = f"Clusters_P1_{scope}_{cluster_set}.csv"
        print("P1: " + fname)
        entity_col = "Phase 1"
    else:
        cluster_dir = P2_CLUSTER_DIR
        fname = f"Clusters_P2_{scope}_{cluster_set}.csv"
        print("P2: " + fname)
        entity_col = "Phase 2"

    path = os.path.join(cluster_dir, fname)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Cluster file not found: {path}")

    df = pd.read_csv(path, sep=None, engine="python")
    if entity_col not in df.columns or "Cluster" not in df.columns:
        raise ValueError(f"Cluster file {path} must contain '{entity_col}' and 'Cluster' columns.")

    return df, entity_col


# -----------------------------------
# PROCESS A SINGLE CORRELATION FILE
# -----------------------------------

def generate_heatmaps_for_file(excel_path: str, kind: str):
    print(f"\n=== Processing correlation file: {excel_path} ({kind}) ===")
    base_name = os.path.splitext(os.path.basename(excel_path))[0]

    # Output dir for this file
    out_dir = os.path.join(HEATMAP_BASE_DIR, kind, base_name)
    ensure_dir(out_dir)

    # Parse scope + cluster_set from file name to locate cluster assignments
    scope, cluster_set = parse_scope_and_cluster_set(base_name)

    xls = pd.ExcelFile(excel_path)

    # Decide entity labels and sheet names
    if kind == "P1":
        entity_col_tags = "Phase 1"
        phi_sheet = "Phase_1_Phi"
        spear_sheet = "Phase_1_Spearman"
        # entity_title_base = "Correlation results - Phase 1"
        # cluster_title_base = "Correlation results - Phase 1"
        entity_title_base = "Phase 1"
        cluster_title_base = "Phase 1"
    else:
        entity_col_tags = "Phase 2"
        phi_sheet = "Phase_2_Phi"   
        spear_sheet = "Phase_2_Spearman"
        # entity_title_base = "Correlation results - Phase 2"
        # cluster_title_base = "Correlation results - Phase 2"
        entity_title_base = "Phase 2"
        cluster_title_base = "Phase 2"

    # ----------------- ENTITY-LEVEL (Descriptors), PER CLUSTER -----------------

    df_entity_all = []

    if phi_sheet in xls.sheet_names:
        df_phi = pd.read_excel(xls, sheet_name=phi_sheet)
        if entity_col_tags in df_phi.columns:
            df_entity_all.append(df_phi[["Outcome", entity_col_tags, "Correlation", "P_value"]])
        else:
            print(f"⚠️ Column '{entity_col_tags}' not found in sheet '{phi_sheet}' of {excel_path}")
    else:
        print(f"⚠️ Sheet '{phi_sheet}' not found in {excel_path}")

    if spear_sheet in xls.sheet_names:
        df_spear = pd.read_excel(xls, sheet_name=spear_sheet)
        if not df_spear.empty and entity_col_tags in df_spear.columns:
            df_entity_all.append(df_spear[["Outcome", entity_col_tags, "Correlation", "P_value"]])
        else:
            print(f"⚠️ No data or '{entity_col_tags}' column missing in sheet '{spear_sheet}' of {excel_path}")
    else:
        print(f"⚠️ Sheet '{spear_sheet}' not found in {excel_path}")

    if df_entity_all:
        df_entity_merged = pd.concat(df_entity_all, ignore_index=True)

        # Load cluster assignments for this scope+cluster_set+kind
        try:
            df_clusters, cluster_entity_col = load_cluster_assignments(kind, scope, cluster_set)
        except Exception as e:
            print(f"⚠️ Could not load cluster assignments for {base_name}: {e}")
            df_clusters = None

        if df_clusters is not None:
            cluster_groups = df_clusters.groupby("Cluster")[cluster_entity_col].apply(list).to_dict()

            # Decide suffix from scope
            if scope == "All_Guidelines":
                suffix = "a"
            elif scope == "Only_Rules":
                suffix = "b"
            else:
                suffix = ""

            for cluster_id, entities in cluster_groups.items():
                df_cluster_entities = df_entity_merged[
                    df_entity_merged[entity_col_tags].isin(entities)
                ].copy()

                if df_cluster_entities.empty:
                    print(f"⚠️ No correlation rows for {kind} in Cluster {cluster_id} for {base_name}. Skipping.")
                    continue

                # Apply label with suffix (e.g. 7a / 7b)
                cluster_label = f"{cluster_id}{suffix}"

                cluster_file = os.path.join(
                    out_dir,
                    f"{base_name}_{kind}_Cluster_{cluster_label}_Heatmap.png"
                )

                entity_title = f"{entity_title_base} - Cluster {cluster_label}"

                plot_entity_heatmap_for_cluster(
                    df_corr=df_cluster_entities,
                    entity_col=entity_col_tags,
                    value_col="Correlation",
                    title=entity_title,
                    out_path=cluster_file,
                )
        else:
            print(f"⚠️ Skipping per-cluster entity heatmaps for {base_name} due to missing clusters.")
    else:
        print(f"⚠️ No entity-level correlation data found for {excel_path}")

    # ----------------- CLUSTER-LEVEL MERGED -----------------

    df_cluster_all = []

    if "Cluster_Phi" in xls.sheet_names:
        df_cphi = pd.read_excel(xls, sheet_name="Cluster_Phi")
        if "Cluster" in df_cphi.columns:
            df_cluster_all.append(df_cphi[["Outcome", "Cluster", "Correlation", "P_value"]])
        else:
            print(f"⚠️ Column 'Cluster' not found in sheet 'Cluster_Phi' of {excel_path}")
    else:
        print(f"⚠️ Sheet 'Cluster_Phi' not found in {excel_path}")

    if "Cluster_Spearman" in xls.sheet_names:
        df_cspear = pd.read_excel(xls, sheet_name="Cluster_Spearman")
        if not df_cspear.empty and "Cluster" in df_cspear.columns:
            df_cluster_all.append(df_cspear[["Outcome", "Cluster", "Correlation", "P_value"]])
        else:
            print(f"⚠️ No data or 'Cluster' column missing in sheet 'Cluster_Spearman' of {excel_path}")
    else:
        print(f"⚠️ Sheet 'Cluster_Spearman' not found in {excel_path}")

    if df_cluster_all:
        df_cluster_merged = pd.concat(df_cluster_all, ignore_index=True)
        out_path_cluster = os.path.join(out_dir, f"{base_name}_Clusters_Merged_Heatmap.png")

        # Decide suffix from scope (same logic as above)
        if scope == "All_Guidelines":
            suffix = "a"
        elif scope == "Only_Rules":
            suffix = "b"
        else:
            suffix = ""

        # Relabel clusters: 1 -> "1a" / "1b"
        df_cluster_merged["Cluster"] = df_cluster_merged["Cluster"].astype(str) + suffix

        if scope == "All_Guidelines":
            cluster_title = f"{cluster_title_base} - Guideline set A - Cluster Overview"
        elif scope == "Only_Rules":
            cluster_title = f"{cluster_title_base} - Guideline set B - Cluster Overview"

        plot_cluster_heatmap(
            df_corr=df_cluster_merged,
            cluster_col="Cluster",
            value_col="Correlation",
            title=cluster_title,
            out_path=out_path_cluster,
        )

    else:
        print(f"⚠️ No cluster-level correlation data found for {excel_path}")


# -----------------------------------
# MAIN
# -----------------------------------

if __name__ == "__main__":
    print("=== Generating per-cluster correlation heatmaps ===")

    ensure_dir(HEATMAP_BASE_DIR)
    ensure_dir(P1_CORR_DIR)
    ensure_dir(P2_CORR_DIR)

    # Load Outcome order once
    OUTCOME_ORDER = load_outcome_order()
    if OUTCOME_ORDER is not None:
        print(f"✅ Outcome order loaded from metavariables file: {OUTCOME_ORDER}")
    else:
        print("⚠️ Using default Outcome ordering from correlation files.")

    P1_files = glob.glob(os.path.join(P1_CORR_DIR, "Correlation_Results_P1_*.xlsx"))
    P2_files = glob.glob(os.path.join(P2_CORR_DIR, "Correlation_Results_P2_*.xlsx"))

    print(f"Found {len(P1_files)} P1 correlation files.")
    for f in P1_files:
        generate_heatmaps_for_file(f, kind="P1")

    print(f"\nFound {len(P2_files)} P2 correlation files.")
    for f in P2_files:
        generate_heatmaps_for_file(f, kind="P2")
    print("\n✅ All per-cluster heatmaps generated.")
