import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
n = 80

# -------------------------------
# 1. Positive monotonic (curved, increasing)
# -------------------------------
x_pos = np.linspace(0, 10, n)
y_pos = np.log1p(x_pos) * 10 + np.random.normal(0, 0.5, n)

# -------------------------------
# 2. Negative monotonic (curved, decreasing)
# -------------------------------
x_neg = np.linspace(0, 10, n)
y_neg = -np.sqrt(x_neg) * 10 + 30 + np.random.normal(0, 0.5, n)

# -------------------------------
# 3. Non-monotonic (clear inverted-U shape)
# -------------------------------
x_non = np.linspace(0, 10, n)
y_non = -1 * (x_non - 5) ** 2 + 25 + np.random.normal(0, 0.8, n)

# -------------------------------
# Plotting
# -------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

titles = [
    "Positive monotonic\n(non-linear)",
    "Negative monotonic\n(non-linear)",
    "Non-monotonic"
]

datasets = [
    (x_pos, y_pos),
    (x_neg, y_neg),
    (x_non, y_non)
]

for ax, (x, y), title in zip(axes, datasets, titles):
    ax.scatter(x, y, alpha=0.85, edgecolor="black")
    ax.set_title(title, fontsize=12)

    # Remove ticks and labels
    ax.set_xticks([])
    ax.set_yticks([])

    # Remove axis labels completely
    ax.set_xlabel("")
    ax.set_ylabel("")

    # Light grid for aesthetics
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("monotonic_examples_clean.png", dpi=300)
plt.show()
