# Part B-2: Clustering using k-Means and DBSCAN, with visualization
import numpy as np
import matplotlib.pyplot as plt
plt.switch_backend("Agg")        # save plot to file, no display needed
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler

X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=42)
X = StandardScaler().fit_transform(X)

kmeans = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)
dbscan_labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)

print("k-Means labels:", np.unique(kmeans.labels_))
print("DBSCAN labels:", np.unique(dbscan_labels), "(-1 = noise)")
print("Noise points:", list(dbscan_labels).count(-1))

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=kmeans.labels_, cmap="viridis", s=30)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            c="red", marker="X", s=150, label="Centroids")
plt.title("k-Means Clustering"); plt.legend()
plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=dbscan_labels, cmap="viridis", s=30)
plt.title("DBSCAN Clustering")
plt.tight_layout()
plt.savefig("screenshots/PartB_2_clusters.png")
print("Cluster plot saved: screenshots/PartB_2_clusters.png")

