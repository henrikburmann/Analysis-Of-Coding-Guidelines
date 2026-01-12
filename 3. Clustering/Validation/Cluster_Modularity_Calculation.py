import os
import numpy as np
import pandas as pd
import networkx as nx

from community import community_louvain
from sklearn.metrics import normalized_mutual_info_score

# =====================================
# CONFIG
# =====================================

# Descriptor (tag/keyword) binary matrices
P1_ONLY_RULES_FILE      = "../../2. Data structuring and Feature Descriptor Extraction/Output/Phase 1/Extracted_Tags_Only_Rules.csv"
P1_ALL_GUIDELINES_FILE  = "../../2. Data structuring and Feature Descriptor Extraction/Output/Phase 1/Extracted_Tags_All_Guidelines.csv"

P2_ONLY_RULES_FILE     = "../../2. Data structuring and Feature Descriptor Extraction/Output/Phase 2/Extracted_Tags_Only_Rules.csv"
P2_ALL_GUIDELINES_FILE = "../../2. Data structuring and Feature Descriptor Extraction/Output/Phase 2/Extracted_Tags_All_Guidelines.csv"
# Validation output
VAL_BASE_DIR = "Output/Cluster_Validation"
os.makedirs(VAL_BASE_DIR, exist_ok=True)

# Jaccard graph settings (should match clustering script)
MIN_JACCARD = 0.01

# Frequency thresholds
OCC_CONFIGS = {
    "All": 1,
    "Min2": 2,
}

# Number of runs / null graphs
N_LOUVAIN_RUNS = 20
N_NULL_GRAPHS  = 100

RANDOM_STATE_BASE = 42  # base seed for reproducibility


# =====================================
# UTILS
# =====================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def build_jaccard_graph_from_binary(df, min_occ: int):
    """
    From a descriptor×guideline binary matrix:
      - df: DataFrame, first column = rule code, remaining 0/1 descriptor columns
      - min_occ: minimum # guidelines a descriptor must appear in
    Returns:
      G (networkx.Graph), node_order (list of descriptor names)
    """
    desc_cols = df.columns[1:]
    X_full = df[desc_cols].T.to_numpy(dtype=int)          # shape: n_desc × n_rules
    desc_names_full = np.array(desc_cols)
    desc_freq_full = X_full.sum(axis=1)

    # Filter by occurrence
    mask = desc_freq_full >= min_occ
    X = X_full[mask]
    desc_names = desc_names_full[mask]
    desc_freq = desc_freq_full[mask]

    if len(desc_names) == 0:
        print(f"⚠️ No descriptors meet min_occ = {min_occ}.")
        return None, []

    # Build Jaccard graph (unweighted for validation)
    G = nx.Graph()
    G.add_nodes_from(desc_names)

    co_matrix = np.dot(X, X.T)  # co-occurrence counts
    np.fill_diagonal(co_matrix, 0)
    union_matrix = desc_freq[:, None] + desc_freq[None, :] - co_matrix

    jaccard_matrix = np.divide(
        co_matrix,
        union_matrix,
        out=np.zeros_like(co_matrix, dtype=float),
        where=union_matrix != 0,
    )

    n = len(desc_names)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            w = jaccard_matrix[i, j]
            if w >= MIN_JACCARD:
                # Use unweighted edges for modularity in this validation
                edges.append((desc_names[i], desc_names[j]))

    G.add_edges_from(edges)

    print(
        f"Graph built with {G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges (min_occ={min_occ}, MIN_JACCARD={MIN_JACCARD})"
    )
    return G, list(desc_names)


def louvain_multiple_runs(G, n_runs: int, seed_base: int = 42):
    """
    Run Louvain multiple times and return:
      - list of modularity values
      - list of partitions (dict node -> cluster_id)
    """
    from networkx.algorithms.community import modularity

    Qs = []
    partitions = []

    nodes = list(G.nodes())
    for i in range(n_runs):
        seed = seed_base + i
        part = community_louvain.best_partition(G, random_state=seed)
        partitions.append(part)

        # Convert partition dict to list of sets for networkx.modularity
        comms_dict = {}
        for node, cid in part.items():
            comms_dict.setdefault(cid, []).append(node)
        communities = [set(v) for v in comms_dict.values()]

        Q = modularity(G, communities)  # unweighted modularity
        Qs.append(Q)

    return Qs, partitions


def compute_partition_stability(partitions):
    """
    Compute NMI between all pairs of partitions to measure stability.
    Returns mean NMI and std NMI.
    """
    if len(partitions) < 2:
        return np.nan, np.nan

    nodes = sorted(partitions[0].keys())
    n = len(partitions)
    nmis = []

    for i in range(n):
        for j in range(i + 1, n):
            labels_i = [partitions[i][u] for u in nodes]
            labels_j = [partitions[j][u] for u in nodes]
            nmi = normalized_mutual_info_score(labels_i, labels_j)
            nmis.append(nmi)

    if not nmis:
        return np.nan, np.nan

    return float(np.mean(nmis)), float(np.std(nmis))


def generate_null_graph(G, seed: int = None):
    """
    Generate an unweighted null graph preserving the degree sequence
    using configuration_model.
    """
    # Degree sequence
    deg_seq = [d for _, d in G.degree()]

    # Build configuration model (multigraph)
    null_multi = nx.configuration_model(deg_seq, seed=seed)
    # Convert to simple graph: remove parallel edges, self-loops
    null_simple = nx.Graph(null_multi)
    null_simple.remove_edges_from(nx.selfloop_edges(null_simple))

    # Relabel nodes to match G's node labels order if we want
    # For modularity we don't actually need exact labels, only structure.
    return null_simple


def modularity_null_distribution(G, n_null: int, seed_base: int = 1000):
    """
    Generate n_null degree-preserving random graphs and compute modularity
    via Louvain on each.
    Returns list of Q_null values.
    """
    from networkx.algorithms.community import modularity

    Q_null = []
    for i in range(n_null):
        seed = seed_base + i
        G_null = generate_null_graph(G, seed=seed)
        if G_null.number_of_edges() == 0 or G_null.number_of_nodes() <= 1:
            Q_null.append(np.nan)
            continue

        part_null = community_louvain.best_partition(G_null, random_state=seed)
        comms_dict = {}
        for node, cid in part_null.items():
            comms_dict.setdefault(cid, []).append(node)
        communities_null = [set(v) for v in comms_dict.values()]

        Qn = modularity(G_null, communities_null)
        Q_null.append(Qn)

    # Drop NaNs
    Q_null = [q for q in Q_null if not np.isnan(q)]
    return Q_null


def summarize_modularity(Q_obs, Q_null):
    """
    Build summary stats and empirical p-value for modularity.
    """
    Q_obs = np.array(Q_obs, dtype=float)
    Q_null = np.array(Q_null, dtype=float)

    Q_obs_mean = float(np.nanmean(Q_obs)) if Q_obs.size else np.nan
    Q_obs_std  = float(np.nanstd(Q_obs))  if Q_obs.size else np.nan

    Q_null_mean = float(np.nanmean(Q_null)) if Q_null.size else np.nan
    Q_null_std  = float(np.nanstd(Q_null))  if Q_null.size else np.nan
    
    # Empirical one-sided p-value: P(Q_null >= Q_obs_mean)
    if Q_null.size and not np.isnan(Q_obs_mean):
        p_emp = float(np.mean(Q_null >= Q_obs_mean))
    else:
        p_emp = np.nan

    # z-score
    if Q_null_std > 0 and not np.isnan(Q_obs_mean) and not np.isnan(Q_null_mean):
        z = (Q_obs_mean - Q_null_mean) / Q_null_std
    else:
        z = np.nan

    return {
        "Q_obs_mean": Q_obs_mean,
        "Q_obs_std": Q_obs_std,
        "Q_null_mean": Q_null_mean,
        "Q_null_std": Q_null_std,
        "Q_z_score": z,
        "Q_p_empirical": p_emp,
    }


# =====================================
# RUN VALIDATION FOR ONE CASE
# =====================================

def validate_one_case(kind: str, scope: str, freq_name: str, input_file: str):
    """
    kind: 'Tags' or 'Keywords'
    scope: 'Only_Rules' or 'All_Guidelines'
    freq_name: 'All' or 'Min2'
    input_file: path to descriptor binary matrix
    """
    print(f"\n=== VALIDATION [{kind}] — {scope} / {freq_name} ===")

    min_occ = OCC_CONFIGS[freq_name]

    # Output dir and file
    out_dir = os.path.join(VAL_BASE_DIR, kind)
    ensure_dir(out_dir)
    out_name = f"Validation_{kind}_{scope}_{freq_name}.xlsx"
    out_path = os.path.join(out_dir, out_name)

    # Load binary matrix
    df = pd.read_csv(input_file, sep=None, engine="python")

    # Build Jaccard graph
    G, node_order = build_jaccard_graph_from_binary(df, min_occ=min_occ)
    if G is None or G.number_of_nodes() <= 1:
        print(f"⚠️ Skipping {kind} / {scope} / {freq_name}: graph too small.")
        return

    # Basic graph stats
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    avg_deg = 2.0 * n_edges / n_nodes if n_nodes > 0 else np.nan

    # ---------------------------------
    # Louvain on real graph (multiple runs)
    # ---------------------------------
    Q_obs, partitions = louvain_multiple_runs(G, n_runs=N_LOUVAIN_RUNS, seed_base=RANDOM_STATE_BASE)
    n_comms_list = []
    for part in partitions:
        n_comms_list.append(len(set(part.values())))

    # Stability via NMI between runs
    nmi_mean, nmi_std = compute_partition_stability(partitions)

    # ---------------------------------
    # Degree-preserving null graphs modularity
    # ---------------------------------
    Q_null = modularity_null_distribution(G, n_null=N_NULL_GRAPHS, seed_base=RANDOM_STATE_BASE + 1000)

    if not Q_null:
        print("⚠️ No valid null modularity values computed.")
        Q_null = [np.nan]

    mod_summary = summarize_modularity(Q_obs, Q_null)

    # ---------------------------------
    # Build DataFrames for saving
    # ---------------------------------
    # Summary
    df_summary = pd.DataFrame(
        [
            {
                "Kind": kind,
                "Scope": scope,
                "FreqSet": freq_name,
                "min_occ": min_occ,
                "MIN_JACCARD": MIN_JACCARD,
                "Nodes": n_nodes,
                "Edges": n_edges,
                "Avg_Degree": avg_deg,
                "N_Louvain_Runs": N_LOUVAIN_RUNS,
                "N_Null_Graphs": N_NULL_GRAPHS,
                "NMI_mean": nmi_mean,
                "NMI_std": nmi_std,
                **mod_summary,
            }
        ]
    )

    # Observed modularity runs
    df_obs_runs = pd.DataFrame(
        {
            "Run": list(range(1, len(Q_obs) + 1)),
            "Modularity": Q_obs,
            "Num_Communities": n_comms_list,
        }
    )

    # Null modularity
    df_null = pd.DataFrame(
        {
            "Null_Run": list(range(1, len(Q_null) + 1)),
            "Modularity": Q_null,
        }
    )

    # Optional: community size distribution for the *best* observed run
    best_idx = int(np.nanargmax(Q_obs)) if Q_obs else 0
    best_part = partitions[best_idx]
    comm_sizes = {}
    for node, cid in best_part.items():
        comm_sizes[cid] = comm_sizes.get(cid, 0) + 1
    df_comm_sizes = pd.DataFrame(
        sorted(comm_sizes.items(), key=lambda x: x[0]),
        columns=["Cluster_ID", "Size"],
    )

    # ---------------------------------
    # Save to Excel
    # ---------------------------------
    with pd.ExcelWriter(out_path) as writer:
        df_summary.to_excel(writer, sheet_name="Summary", index=False)
        df_obs_runs.to_excel(writer, sheet_name="Observed_Modularity", index=False)
        df_null.to_excel(writer, sheet_name="Null_Modularity", index=False)
        df_comm_sizes.to_excel(writer, sheet_name="BestRun_ClusterSizes", index=False)

    print(f"✅ Validation report saved → {out_path}")


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":
    print("=== Jaccard + Louvain Cluster Validation (Null Models + Stability) ===")

    # TAGS
    validate_one_case(
        kind="P1",
        scope="Only_Rules",
        freq_name="All",
        input_file=P1_ONLY_RULES_FILE,
    )
    validate_one_case(
        kind="P1",
        scope="Only_Rules",
        freq_name="Min2",
        input_file=P1_ONLY_RULES_FILE,
    )
    validate_one_case(
        kind="P1",
        scope="All_Guidelines",
        freq_name="All",
        input_file=P1_ALL_GUIDELINES_FILE,
    )
    validate_one_case(
        kind="P1",
        scope="All_Guidelines",
        freq_name="Min2",
        input_file=P1_ALL_GUIDELINES_FILE,
    )

    # KEYWORDS
    validate_one_case(
        kind="P2",
        scope="Only_Rules",
        freq_name="All",
        input_file=P2_ONLY_RULES_FILE,
    )
    validate_one_case(
        kind="P2",
        scope="Only_Rules",
        freq_name="Min2",
        input_file=P2_ONLY_RULES_FILE,
    )
    validate_one_case(
        kind="P2",
        scope="All_Guidelines",
        freq_name="All",
        input_file=P2_ALL_GUIDELINES_FILE,
    )
    validate_one_case(
        kind="P2",
        scope="All_Guidelines",
        freq_name="Min2",
        input_file=P2_ALL_GUIDELINES_FILE,
    )

    print("\n✅ All validation runs completed.")
