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

    plt.title(title)
    plt.axis("off")
    plt.tight_layout()

    path = os.path.join(OUT_DIR, filename)
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")
    return path


def induced_graph(G, partition):
    return community_louvain.induced_graph(partition, G, weight="weight")


def export_panel_2x2(image_paths, titles, out_name):
    imgs = [Image.open(p) for p in image_paths]

    w = min(i.size[0] for i in imgs)
    h = min(i.size[1] for i in imgs)
    imgs = [i.resize((w, h), Image.LANCZOS) for i in imgs]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, img, title in zip(axes.flatten(), imgs, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=12)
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
    panel_titles = []

    # --------------------------------------------------
    # STEP 0: Initial graph (grey)
    # --------------------------------------------------
    grey = ["lightgrey"] * len(nodes)

    p0_weighted = draw_graph(
        G, posG, grey,
        title="Step 0: Initial graph (no communities, weighted)",
        filename="01_step0_initial_weighted.png",
        show_edge_weights=True,
        figsize=(13, 10)
    )

    p0_clean = draw_graph(
        G, posG, grey,
        title="Step 0: Initial graph (no communities)",
        filename="01_step0_initial_clean.png",
        show_edge_weights=False
    )

    panel_images.append(p0_clean)
    panel_titles.append("(a) Initial graph")

    # --------------------------------------------------
    # Louvain dendrogram
    # --------------------------------------------------
    dendrogram = community_louvain.generate_dendrogram(
        G, weight="weight", random_state=SEED
    )

    # --------------------------------------------------
    # STEP 1: First assignment
    # --------------------------------------------------
    part_prev = community_louvain.partition_at_level(dendrogram, 0)
    communities = sorted(set(part_prev.values()))

    cmap = plt.get_cmap("tab10")
    comm_color = {c: cmap(i % 10) for i, c in enumerate(communities)}

    colors_lvl1 = [comm_color[part_prev[n]] for n in nodes]

    p1_weighted = draw_graph(
        G, posG, colors_lvl1,
        title="Step 1: First Louvain assignment (weighted)",
        filename="02_step1_original_weighted.png",
        show_edge_weights=True
    )

    p1_clean = draw_graph(
        G, posG, colors_lvl1,
        title="Step 1: First Louvain assignment",
        filename="02_step1_original_clean.png",
        show_edge_weights=False
    )

    panel_images.append(p1_clean)
    panel_titles.append("(b) First assignment")

    # --------------------------------------------------
    # STEP 1: Aggregated graph (always weighted)
    # --------------------------------------------------
    Gc_prev = induced_graph(G, part_prev)
    posC = stable_layout(Gc_prev, SEED)

    comm_nodes = list(Gc_prev.nodes())
    comm_colors = [comm_color[c] for c in comm_nodes]

    p1_agg = draw_graph(
        Gc_prev, posC, comm_colors,
        title="Step 1: Aggregated community graph",
        filename="03_step1_aggregated.png",
        show_edge_weights=True,
        node_size=650
    )

    panel_images.append(p1_agg)
    panel_titles.append("(c) Aggregated communities")

    # --------------------------------------------------
    # Further Louvain levels (colors preserved)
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
            title=f"Step {i+1}: Louvain communities (weighted)",
            filename=f"{i+3:02d}_step{i+1}_original_weighted.png",
            show_edge_weights=True
        )

        draw_graph(
            G, posG, colors,
            title=f"Step {i+1}: Louvain communities",
            filename=f"{i+3:02d}_step{i+1}_original_clean.png",
            show_edge_weights=False
        )

        Gc = induced_graph(G, part)
        posC = stable_layout(Gc, SEED)

        draw_graph(
            Gc, posC,
            [new_color_map[c] for c in Gc.nodes()],
            title=f"Step {i+1}: Aggregated community graph",
            filename=f"{i+3:02d}_step{i+1}_aggregated.png",
            show_edge_weights=True,
            node_size=650
        )

        part_prev = part
        prev_color_map = new_color_map

    # --------------------------------------------------
    # Ground truth (NO weights)
    # --------------------------------------------------
    gt = nx.get_node_attributes(G, "club")
    gt_colors = ["tab:blue" if gt[n] == "Mr. Hi" else "tab:orange" for n in nodes]

    pgt = draw_graph(
        G, posG, gt_colors,
        title="Ground truth split (Mr. Hi vs Officer)",
        filename="99_ground_truth_split.png",
        show_edge_weights=False
    )

    panel_images.append(pgt)
    panel_titles.append("(d) Ground truth")

    # --------------------------------------------------
    # PANEL FIGURE (clean, no weights)
    # --------------------------------------------------
    export_panel_2x2(
        panel_images,
        panel_titles,
        out_name="00_panel_2x2_clean_overview.png"
    )


if __name__ == "__main__":
    main()
