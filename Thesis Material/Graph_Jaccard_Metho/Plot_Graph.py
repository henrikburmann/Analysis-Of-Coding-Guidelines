import networkx as nx
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# 1. Define the Jaccard similarity matrix (example)
# --------------------------------------------------
labels = ["D-1", "D-2", "D-3", "D-4", "D-5"]

jaccard_matrix = np.array([
    [0.0,   0.25,  0.0,   0.0, 0.0625],
    [0.25,  0.0,   0.0,   0.0,   0.125   ],
    [0.0,   0.0,   0.0,   0.5,   0.0   ],
    [0.0,   0.0,   0.5,   0.0,   0.0   ],
    [0.0625,0.125,   0.0,   0.0,   0.0   ],
])



# --------------------------------------------------
# 2. Build weighted graph from Jaccard matrix
# --------------------------------------------------
G = nx.Graph()

for label in labels:
    G.add_node(label)

n = len(labels)
for i in range(n):
    for j in range(i + 1, n):
        weight = jaccard_matrix[i, j]
        if weight > 0:
            G.add_edge(labels[i], labels[j], weight=weight)


# --------------------------------------------------
# 3. Plot and SAVE the weighted graph
# --------------------------------------------------
import networkx as nx

# Find connected components
components = list(nx.connected_components(G))

# Compute layout for each component separately
pos = {}
x_offset = 0.0

for comp in components:
    subgraph = G.subgraph(comp)
    sub_pos = nx.spring_layout(
        subgraph,
        seed=42,
        weight="weight",
        k=0.8,
        iterations=100
    )

    # Shift each component slightly on x-axis
    for node, (x, y) in sub_pos.items():
        pos[node] = (x + x_offset, y)

    x_offset += 1.2   # control distance between components



weights = nx.get_edge_attributes(G, "weight")
edge_widths = [3 * weights[e] for e in G.edges()]  # scale thickness

plt.figure(figsize=(8, 6))

nx.draw_networkx_nodes(
    G, pos,
    node_size=900,
    node_color="lightblue",
    edgecolors="black"
)
nx.draw_networkx_labels(G, pos, font_size=10)
nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color="gray")

nx.draw_networkx_edge_labels(
    G,
    pos,
    edge_labels={e: f"{w:.3f}" for e, w in weights.items()},
    font_size=9
)

# plt.title("Graph constructed from Jaccard similarity matrix of feature descriptors")
plt.axis("off")
plt.tight_layout()

# 🔽 SAVE FIGURE HERE
plt.savefig("jaccard_similarity_graph.pdf", format = "pdf")
plt.close()

print("Saved: jaccard_similarity_graph.pdf")
