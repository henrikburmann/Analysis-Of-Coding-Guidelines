import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import pandas as pd

# --------------------------------------------------
# Load the Iris dataset
# --------------------------------------------------
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# Put into a dataframe for convenience
df = pd.DataFrame(X, columns=feature_names)
df["species"] = y

# --------------------------------------------------
# FIGURE 1: Natural clusters (Petal Length vs Petal Width)
# --------------------------------------------------
plt.figure(figsize=(8, 6))

for species_id, species_name in enumerate(target_names):
    subset = df[df["species"] == species_id]
    plt.scatter(
        subset["petal length (cm)"],
        subset["petal width (cm)"],
        label=species_name,
        alpha=0.7,
        edgecolor="black",
        s=80
    )

plt.xlabel("Petal length (cm)", fontsize=12)
plt.ylabel("Petal width (cm)", fontsize=12)
plt.title("Iris Dataset — Natural Clusters by Species", fontsize=14)
plt.legend(title="Species")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("iris_natural_clusters.png", dpi=300)
plt.show()

# --------------------------------------------------
# FIGURE 2: K-Means clustering on PCA-reduced data
# --------------------------------------------------
# Dimensionality reduction to 2D for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# K-means clustering
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

plt.figure(figsize=(8, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=80,
    edgecolor="black",
    alpha=0.7
)

# Plot centroids
centroids = kmeans.cluster_centers_
centroids_pca = pca.transform(centroids)
plt.scatter(
    centroids_pca[:, 0],
    centroids_pca[:, 1],
    marker="X",
    s=200,
    c="red",
    label="Centroids"
)

plt.xlabel("PCA Component 1", fontsize=12)
plt.ylabel("PCA Component 2", fontsize=12)
plt.title("K-Means Clustering of Iris Dataset (2D PCA Projection)", fontsize=14)
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("iris_kmeans_pca.png", dpi=300)
plt.show()
