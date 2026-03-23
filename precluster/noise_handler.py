from __future__ import annotations

import numpy as np
from sklearn.neighbors import KNeighborsClassifier


class NoiseHandler:
    """Handle HDBSCAN noise points (-1)."""

    def __init__(self, strategy: str = "knn_assign", n_neighbors: int = 5):
        self.strategy = strategy
        self.n_neighbors = int(n_neighbors)

    def handle(self, X_emb: np.ndarray, labels: np.ndarray) -> np.ndarray:
        labels = np.asarray(labels).copy()
        noise_mask = labels == -1
        if not np.any(noise_mask):
            return labels
        if self.strategy != "knn_assign":
            return labels

        valid_mask = ~noise_mask
        if np.sum(valid_mask) < 2:
            labels[noise_mask] = 0
            return labels

        n_neighbors = max(1, min(self.n_neighbors, int(np.sum(valid_mask))))
        knn = KNeighborsClassifier(n_neighbors=n_neighbors)
        knn.fit(X_emb[valid_mask], labels[valid_mask])
        labels[noise_mask] = knn.predict(X_emb[noise_mask])
        return labels

