import os
import networkx as nx
import matplotlib.pyplot as plt
from PIL import Image
import community as community_louvain

# ======================================================
# CONFIGURATION
# ======================================================
OUT_DIR = "karate_louvain_final"
SEED = 42

os.makedirs(OUT_DIR, exist_ok=True)

# ======================================================
# HELPERS
# ======================================================
def stable_layout(G, seed=42):
    return nx.spring_layout(G, seed=seed)

def draw_graph(
    G, pos, node_colors, title, filename,
    show_edge_weights=False,
    node_size=550,
    font_size=9,
    figsize=(11, 8)
):
    plt.figure(figsize=figsize)

    nx.draw_networkx_edges(G, pos, alpha=0.6)
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=node_size,
        edgecolors="black",
        linewidths=0.8
    )
    nx.draw_networkx_labels(G, pos, font_size=font_size)

    if show_edge_weights:
        weights = nx.get_edge_attributes(G, "weight")
        weights = {e: (round(w, 2) if isinstance(w, float) else w)
                   for e, w in weights.items()}
        nx.draw_networkx_edge_labels(
            G, pos,
            edge_labels=weights,
            font_size=8,
            rotate=False,
            bbox=dict(boxstyle="round,pad=0.15",
                      fc="white", ec="none", alpha=0.7)
        )

    # plt.title(title)        # ONLY big title
    plt.axis("off")
    plt.tight_layout()

    path = os.path.join(OUT_DIR, filename)
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")
    return path


def induced_graph(G, partition):
    return community_louvain.induced_graph(partition, G, weight="weight")

def aggregated_positions_from_base(pos_base, partition):
    """
    Create positions for aggregated (community) nodes by placing each community node
    at the centroid of its member nodes' positions in the original graph.

    pos_base: dict[node] -> (x, y) for original graph nodes
    partition: dict[node] -> community_id
    Returns: dict[community_id] -> (x, y)
    """
    sums = {}
    counts = {}

    for n, c in partition.items():
        x, y = pos_base[n]
        if c not in sums:
            sums[c] = [0.0, 0.0]
            counts[c] = 0
        sums[c][0] += x
        sums[c][1] += y
        counts[c] += 1

    pos_comm = {c: (sums[c][0] / counts[c], sums[c][1] / counts[c]) for c in sums}
    return pos_comm


def export_panel_3x2(image_paths, out_name):
    imgs = [Image.open(p) for p in image_paths]

    w = min(i.size[0] for i in imgs)
    h = min(i.size[1] for i in imgs)
    imgs = [i.resize((w, h), Image.LANCZOS) for i in imgs]

    fig, axes = plt.subplots(3, 2, figsize=(14, 15))
    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for ax, img in zip(axes, imgs):
        ax.imshow(img)
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, out_name)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

# ======================================================
# MAIN
# ======================================================
def main():
    G = nx.karate_club_graph()
    nodes = list(G.nodes())
    posG = stable_layout(G, SEED)

    panel_images = []

    # --------------------------------------------------
    # STEP 0
    # --------------------------------------------------
    grey = ["lightgrey"] * len(nodes)

    draw_graph(
        G, posG, grey,
        title="Step 0",
        filename="01_step0_initial_weighted.png",
        show_edge_weights=True,
        figsize=(13, 10)
    )

    p0_clean = draw_graph(
        G, posG, grey,
        title="Step 0",
        filename="01_step0_initial_clean.png",
        show_edge_weights=False
    )

    panel_images.append(p0_clean)

    # --------------------------------------------------
    # Louvain dendrogram
    # --------------------------------------------------
    dendrogram = community_louvain.generate_dendrogram(
        G, weight="weight", random_state=SEED
    )

    # --------------------------------------------------
    # STEP 1
    # --------------------------------------------------
    part_prev = community_louvain.partition_at_level(dendrogram, 0)
    communities = sorted(set(part_prev.values()))

    cmap = plt.get_cmap("tab10")
    comm_color = {c: cmap(i % 10) for i, c in enumerate(communities)}
    colors_lvl1 = [comm_color[part_prev[n]] for n in nodes]

    draw_graph(
        G, posG, colors_lvl1,
        title="Step 1",
        filename="02_step1_original_weighted.png",
        show_edge_weights=True
    )

    p1_clean = draw_graph(
        G, posG, colors_lvl1,
        title="Step 1",
        filename="02_step1_original_clean.png",
        show_edge_weights=False
    )

    panel_images.append(p1_clean)

    # --------------------------------------------------
    # STEP 1 Aggregated (saved only)
    # --------------------------------------------------
    Gc_prev = induced_graph(G, part_prev)
    posC = aggregated_positions_from_base(posG, part_prev)


    draw_graph(
        Gc_prev, posC,
        [comm_color[c] for c in Gc_prev.nodes()],
        title="Step 1",
        filename="03_step1_aggregated.png",
        show_edge_weights=True,
        node_size=650
    )

    # --------------------------------------------------
    # Further Louvain steps
    # --------------------------------------------------
    prev_color_map = comm_color

    for i in range(1, len(dendrogram)):
        part = community_louvain.partition_at_level(dendrogram, i)

        new_color_map = {}
        for new_c in set(part.values()):
            members = [n for n in nodes if part[n] == new_c]
            inherited = min(part_prev[n] for n in members)
            new_color_map[new_c] = prev_color_map[inherited]

        colors = [new_color_map[part[n]] for n in nodes]

        draw_graph(
            G, posG, colors,
            title=f"Step {i+1}",
            filename=f"{i+3:02d}_step{i+1}_original_weighted.png",
            show_edge_weights=True
        )

        p_clean = draw_graph(
            G, posG, colors,
            title=f"Step {i+1}",
            filename=f"{i+3:02d}_step{i+1}_original_clean.png",
            show_edge_weights=False
        )

        panel_images.append(p_clean)

        Gc = induced_graph(G, part)
        posC = aggregated_positions_from_base(posG, part)

        draw_graph(
            Gc, posC,
            [new_color_map[c] for c in Gc.nodes()],
            title=f"Step {i+1}",
            filename=f"{i+3:02d}_step{i+1}_aggregated.png",
            show_edge_weights=True,
            node_size=650
        )

        part_prev = part
        prev_color_map = new_color_map

    # --------------------------------------------------
    # Real outcome
    # --------------------------------------------------
    gt = nx.get_node_attributes(G, "club")
    gt_colors = ["tab:orange" if gt[n] == "Mr. Hi" else "tab:blue" for n in nodes]

    pgt = draw_graph(
        G, posG, gt_colors,
        title="Real outcome",
        filename="99_real_outcome.png",
        show_edge_weights=False
    )

    panel_images.append(pgt)

    # --------------------------------------------------
    # PANEL 3x2 (first 6 images)
    # --------------------------------------------------
    export_panel_3x2(
        panel_images[:6],
        out_name="00_panel_3x2_clean_overview.png"
    )


if __name__ == "__main__":
    main()
