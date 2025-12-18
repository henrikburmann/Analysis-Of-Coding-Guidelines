import os
from PIL import Image
import matplotlib.pyplot as plt


# -------------------------------------------------
# CONFIG
# -------------------------------------------------
FIG_DIR = "karate_louvain_figures"

IMAGES = [
    "01_initial_all_separate_weighted.png",
    "02_louvain_level_1.png",
    "03_louvain_level_2.png",
    "04_ground_truth_split.png",
]

OUTPUT_FILE = "karate_louvain_2x2_overview.png"


# -------------------------------------------------
# LOAD IMAGES
# -------------------------------------------------
imgs = [Image.open(os.path.join(FIG_DIR, f)) for f in IMAGES]

# Ensure all images have the same size
widths, heights = zip(*(img.size for img in imgs))
target_w = min(widths)
target_h = min(heights)

imgs = [img.resize((target_w, target_h), Image.LANCZOS) for img in imgs]


# -------------------------------------------------
# PLOT 2×2 GRID
# -------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

titles = [
    "Level 0: Initial graph (all nodes separate)",
    "Level 1: Louvain – first optimization",
    "Level 2: Louvain – further aggregation",
    "Ground truth: Observed club split",
]

for ax, img, title in zip(axes.flatten(), imgs, titles):
    ax.imshow(img)
    ax.set_title(title, fontsize=12)
    ax.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, OUTPUT_FILE), dpi=300)
plt.close()

print(f"Saved combined figure: {os.path.join(FIG_DIR, OUTPUT_FILE)}")
