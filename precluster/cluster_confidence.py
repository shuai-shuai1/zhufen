from __future__ import annotations

import numpy as np


class ClusterConfidence:
    """Compute confidence from membership strengths and center distance."""

    def compute(self, X_emb: np.ndarray, labels: np.ndarray, strengths: np.ndarray | None = None) -> np.ndarray:
        labels = np.asarray(labels)
        n = len(labels)
        if strengths is None:
            confidence = np.ones(n, dtype=np.float32)
        else:
            confidence = np.asarray(strengths, dtype=np.float32).copy()
            confidence = np.nan_to_num(confidence, nan=0.0, posinf=1.0, neginf=0.0)
            confidence = np.clip(confidence, 0.0, 1.0)

        for label in np.unique(labels):
            mask = labels == label
            if np.sum(mask) <= 1:
                continue
            cluster_points = X_emb[mask]
            center = np.mean(cluster_points, axis=0, keepdims=True)
            dists = np.linalg.norm(cluster_points - center, axis=1)
            max_dist = float(np.max(dists)) + 1e-6
            dist_factor = 1.0 - (dists / max_dist)
            confidence[mask] *= np.clip(dist_factor, 0.0, 1.0)

        return np.clip(confidence.astype(np.float32), 0.0, 1.0)

