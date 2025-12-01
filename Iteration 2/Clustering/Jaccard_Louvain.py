import pandas as pd
import numpy as np
import networkx as nx
import os
from community import community_louvain  # pip install python-louvain


# ---------------------------- THE ONLY THINGS TO BE CHANGED ----------------------------
IS_ONLY_RULES = False  # Set to False to process all guidelines
IS_WITHOUT_SINGLES = True  # Set to True to remove non-frequent tags
# ---------------------------- THE ONLY THINGS TO BE CHANGED ----------------------------



# ----------------------------
# CONFIG
# ----------------------------

if IS_ONLY_RULES:
    INPUT_FILE = "../Input_files/Tags_rules_binary.csv"  # File with only rules
    OUTPUT_DIR = "../Results/Rules/Clustering"
else:
    INPUT_FILE = "../Input_files/Tags_all_guidelines_binary.csv"  # File with all guidelines
    OUTPUT_DIR = "../Results/Guidelines/Clustering"

if IS_WITHOUT_SINGLES:
    OUTPUT_FILE_SUFFIX = "Jaccard_Louvain_Remove_Nonfrequent_Tags.xlsx"
else:
    OUTPUT_FILE_SUFFIX = "Jaccard_Louvain_With_All_Tags.xlsx"
    

os.makedirs(OUTPUT_DIR, exist_ok=True) # Creates directory if it doesn't exist


# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv(INPUT_FILE, dtype=str) # Read all data as string. Dataframe is created with first row as column names and first column as index.
rule_col = df.columns[0] # first column is rule codes

if IS_ONLY_RULES:
    meta_cols = df.columns[1:8]
    tag_cols = df.columns[8:]
else:
    meta_cols = df.columns[1:3]
    tag_cols = df.columns[3:]


print(f"Loaded {len(df)} rules and {len(tag_cols)} tag columns.")

if IS_WITHOUT_SINGLES:
    MIN_TAG_OCCURRENCES = 2      # drop tags that appear in < 2 rules. This is to reduce noise as communitity creation seems random without.
else:
    MIN_TAG_OCCURRENCES = 1      # keep all tags

MIN_JACCARD = 0.05            # minimum Jaccard similarity to keep an edge. To remove very weak connections.
# ----------------------------
# BUILD TAG × RULE MATRIX
# ----------------------------
tags_by_rules = df[tag_cols].T # Transpose dataframe to have tags as rows and rules as columns. It only takes the tag columns
tags_by_rules.index.name = "Tag" # Name the index as "Tag". Needed for exporting to excel later.
X_full = tags_by_rules.to_numpy(dtype=int) # Convert dataframe to numpy array of integers (0s and 1s)
tag_names_full = tags_by_rules.index.to_numpy() # Convert tag names into numpy array
tag_freq = X_full.sum(axis=1) # Count occurrences of each tag across all rules
# ----------------------------
# FILTER RARE TAGS
# ----------------------------
mask = tag_freq >= MIN_TAG_OCCURRENCES # boolean mask for tags that meet the minimum occurrence threshold
X = X_full[mask] # keep only corresponding rows in the matrix
tag_names = tag_names_full[mask] # keep only corresponding tag names
tag_freq = tag_freq[mask]  # keep only corresponding frequencies

print(f"Kept {len(tag_names)} tags (appearing ≥ {MIN_TAG_OCCURRENCES} rules). "
      f"Removed {(~mask).sum()} rare tags.")

# ----------------------------
# BUILD GRAPH WITH JACCARD WEIGHTS
# ----------------------------
G = nx.Graph() # Initializes empty graph
G.add_nodes_from(tag_names) # Adds tags as nodes
co_matrix = np.dot(X, X.T) # Matrix multiplication creating a co-occurence matrix. 
#Each entry (i, j) is the count of rules where both tag i and tag j appear. 
# E.g., the number 3 would mean the tags co-occur in 3 rules. Computes |Ai​∩Aj|
np.fill_diagonal(co_matrix, 0) # set diagonal to 0 to ignore self-co-occurrences
# compute union size for each pair
union_matrix = tag_freq[:, None] + tag_freq[None, :] - co_matrix #Compute union size for each pair of tags. ∣Ai​∪Aj​∣=∣Ai​∣+∣Aj​∣−∣Ai​∩Aj​∣
# Compues Jaccard similarity by dividing co-occurrence by union size. Handles division by zero by setting those entries to 0.
jaccard_matrix = np.divide(co_matrix, union_matrix,
                           out=np.zeros_like(co_matrix, dtype=float),
                           where=union_matrix != 0)             
#Iterates over upper triangle of Jaccard matrix to create edges with weights above threshold
edges = [
    (tag_names[i], tag_names[j], float(jaccard_matrix[i, j]))
    for i in range(len(tag_names))
    for j in range(i + 1, len(tag_names))
    if jaccard_matrix[i, j] >= MIN_JACCARD
]

G.add_weighted_edges_from(edges)
print(f"Graph built with {G.number_of_nodes()} tags and {G.number_of_edges()} edges "
      f"(Jaccard ≥ {MIN_JACCARD}).")

# ----------------------------
# LOUVAIN COMMUNITY DETECTION
# ----------------------------
partition = community_louvain.best_partition(G, weight="weight", random_state=42) # Perform Louvain community detection. Random_state ensures reproducibility as the Louvain method is stochastic. Using a fixed seed allows for consistent results across runs.
df_clusters = pd.DataFrame(list(partition.items()), columns=["Tag", "Cluster"]).sort_values("Cluster") # Convert partition dict to dataframe
n_clusters = df_clusters["Cluster"].nunique() # Count unique clusters
print(f"✅ Found {n_clusters} Louvain clusters.")

# ----------------------------
# SAVE RESULTS
# ----------------------------
out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE_SUFFIX)
df_clusters.to_excel(out_path, index=False)
print(f"✅ Saved clusters to {out_path}")

