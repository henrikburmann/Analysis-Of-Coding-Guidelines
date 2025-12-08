import networkx as nx
import matplotlib.pyplot as plt

try:
    import community as community_louvain  # python-louvain package
except ImportError as e:
    raise ImportError(
        "The 'python-louvain' package is required. Install it via:\n"
        "    pip install python-louvain"
    ) from e

# --------------------------------------------------
# Load Zachary's Karate Club graph
# --------------------------------------------------
G = nx.karate_club_graph()

print(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

# --------------------------------------------------
# Louvain community detection
# --------------------------------------------------
# partition is a dict: node -> community_id (0, 1, 2, ...)
partition = community_louvain.best_partition(G)
communities = set(partition.values())
print(f"Detected {len(communities)} communities with Louvain.")

# --------------------------------------------------
# Prepare colors for each community
# --------------------------------------------------
# Map each community to a color index
community_list = sorted(communities)
community_to_index = {c: i for i, c in enumerate(community_list)}

# Color per node based on community
node_colors = [community_to_index[partition[node]] for node in G.nodes()]

# --------------------------------------------------
# Layout for visualization
# --------------------------------------------------
pos = nx.spring_layout(G, seed=42)  # fixed layout for reproducibility

# --------------------------------------------------
# Plot the graph
# --------------------------------------------------
plt.figure(figsize=(8, 6))

# Draw edges
nx.draw_networkx_edges(
    G,
    pos,
    alpha=0.4,
    width=1.0
)

# Draw nodes
nodes = nx.draw_networkx_nodes(
    G,
    pos,
    node_size=350,
    node_color=node_colors,
    cmap=plt.cm.get_cmap("tab10"),
    linewidths=1.0,
    edgecolors="black"
)

# Optionally, draw labels (you can comment this out if it gets cluttered)
nx.draw_networkx_labels(
    G,
    pos,
    font_size=9,
    font_color="white"
)

# Build a legend for communities
# We create one proxy artist per community
from matplotlib.lines import Line2D
handles = []
for c in community_list:
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=f"Community {c}",
            markerfacecolor=plt.cm.get_cmap("tab10")(community_to_index[c]),
            markersize=10,
            markeredgecolor="black"
        )
    )

plt.legend(
    handles=handles,
    loc="best",
    title="Louvain Communities",
    frameon=True
)

plt.title("Zachary's Karate Club — Louvain Community Detection", fontsize=14)
plt.axis("off")
plt.tight_layout()
plt.savefig("karate_louvain_communities.png", dpi=300)
plt.show()
